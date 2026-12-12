#!/usr/bin/env python3
"""Run a small supervised Phase 3 training job on supplied manifest samples."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def supervised_optimizer_step(loss, optimizer, counts):
    """Skip both backward and weight decay when no task has supervision."""
    supervised = any(counts[name] > 0 for name in
                     ("valid_detection", "semantic_points", "instance_points"))
    if supervised:
        loss.backward()
        optimizer.step()
    return supervised


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/perception.yaml"))
    parser.add_argument("--dataset-config", type=Path, help="preprocessing and voxelization configuration")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path,
                        help="separate-scene validation manifest")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--fallback-distance", type=float, default=.5, help="detection assignment distance in working-frame units")
    args = parser.parse_args()
    if min(args.epochs, args.max_steps, args.batch_size) < 1 or args.fallback_distance < 0:
        parser.error("epochs, max-steps and batch-size must be positive")
    if args.output_dir.exists():
        parser.error("output directory already exists")
    import numpy as np
    import torch
    import yaml
    from yolo_pro3d.manifest import read_manifest
    from yolo_pro3d.pipeline import prepare_sample, read_dataset_config, DatasetConfig
    from yolo_pro3d.models.dataset import collate_inference
    from yolo_pro3d.perception.model import YOLOPro3DPerception
    from yolo_pro3d.perception.losses import multitask_loss
    from yolo_pro3d.perception.checkpoint import validate_checkpoint, validate_geometry_protocol
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dataset_config = read_dataset_config(args.dataset_config) if args.dataset_config else DatasetConfig()
    samples = [prepare_sample(sample, dataset_config) for sample in read_manifest(args.manifest, args.dataset_root)]
    validation = []
    if args.validation_manifest:
        validation = [prepare_sample(sample, dataset_config) for sample in read_manifest(args.validation_manifest, args.dataset_root)]
        training_designs = {sample.original.cad.path.resolve() for sample in samples}
        validation_designs = {sample.original.cad.path.resolve() for sample in validation}
        if training_designs & validation_designs:
            raise ValueError("training and validation share a CAD design; use scene-disjoint manifests")
    config = yaml.safe_load(args.config.read_text())
    geometry_protocol = {'unit': samples[0].cloud.coordinates.model.unit.value,
                         'voxel_size': samples[0].voxels.grid.size}
    for sample in samples + validation:
        validate_geometry_protocol({'geometry_protocol': geometry_protocol}, sample)
    model = YOLOPro3DPerception(samples[0].voxels.feature_names, **config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_step = 0
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        validate_checkpoint(checkpoint, config, samples[0].voxels.feature_names)
        validate_geometry_protocol(checkpoint, samples[0])
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        saved_epoch = checkpoint.get("epoch")
        start_epoch = 0 if saved_epoch is None else saved_epoch + 1
    args.output_dir.mkdir(parents=True)
    step = start_step
    taxonomy = {"detection_ids": list(range(config["num_classes"])),
                "semantic_ids": list(range(config["semantic_classes"])), "class_names": None}
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "epoch": None, "config": config,
                "class_taxonomy": taxonomy,
                "orientation": "rotation_6d_first_two_columns", "feature_names": samples[0].voxels.feature_names,
                "geometry_protocol": geometry_protocol},
               args.output_dir / "initial_checkpoint.pt")
    with (args.output_dir / "training.jsonl").open("w") as stream:
        for epoch in range(start_epoch, start_epoch + args.epochs):
            for start in range(0, len(samples), args.batch_size):
                if step >= args.max_steps:
                    break
                batch = samples[start:start + args.batch_size]
                started = time.perf_counter()
                inputs = collate_inference([sample.inference_inputs() for sample in batch])
                optimizer.zero_grad(set_to_none=True)
                predictions = model(inputs)
                loss, parts, counts = multitask_loss(predictions, batch, config["num_classes"], fallback_distance=args.fallback_distance)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite training loss")
                supervised = supervised_optimizer_step(loss, optimizer, counts)
                step += 1
                gradients = [parameter.grad.detach() for parameter in model.parameters() if parameter.grad is not None]
                gradient_norm = (float(torch.sqrt(sum(gradient.square().sum() for gradient in gradients)))
                                 if gradients else None)
                gradient_max = max((float(gradient.abs().max()) for gradient in gradients), default=None)
                record = {"epoch": epoch, "step": step, "optimizer_step": supervised,
                          "total": float(loss.detach()),
                          "gradient_l2": gradient_norm, "gradient_max": gradient_max,
                          "learning_rate": optimizer.param_groups[0]["lr"],
                          "step_seconds": time.perf_counter() - started,
                          **{name: float(value.detach()) for name, value in parts.items()}, **counts}
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                print(json.dumps(record), flush=True)
            if validation:
                model.eval()
                with torch.no_grad():
                    batch = collate_inference([item.inference_inputs() for item in validation])
                    val_loss, val_parts, val_counts = multitask_loss(model(batch), validation, config["num_classes"], fallback_distance=args.fallback_distance)
                stream.write(json.dumps({"epoch": epoch, "step": step, "split": "validation",
                                         "total": float(val_loss),
                                         **{name: float(value) for name, value in val_parts.items()},
                                         **val_counts}) + "\n")
                stream.flush()
                model.train()
            if step >= args.max_steps:
                break
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "epoch": epoch, "config": config,
                "class_taxonomy": taxonomy,
                "orientation": "rotation_6d_first_two_columns", "feature_names": samples[0].voxels.feature_names,
                "geometry_protocol": geometry_protocol},
               args.output_dir / "checkpoint.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
