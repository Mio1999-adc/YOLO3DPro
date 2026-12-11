#!/usr/bin/env python3
"""Validate Phase 2 feature extraction using Phase 1 synthetic samples."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/backbone.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("tests/fixtures/construction/manifest.json"))
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--neck-mode", choices=("none", "fpn", "fpn_pan"))
    parser.add_argument("--check-backward", action="store_true")
    parser.add_argument("--check-optimizer", action="store_true")
    parser.add_argument("--output-report", type=Path)
    args = parser.parse_args()
    report = {"status": "failed", "warnings": [], "errors": []}
    try:
        import torch
        import yaml
        from yolo_pro3d.manifest import read_manifest
        from yolo_pro3d.pipeline import prepare_sample
        from yolo_pro3d.voxelization import collate_sparse
        from yolo_pro3d.models.sparse_backbone import YOLOPro3DFeatureExtractor

        if args.batch_size < 1:
            raise ValueError("batch size must be positive")
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        samples = list(read_manifest(args.manifest, args.dataset_root))
        selected = [prepare_sample(samples[i % len(samples)]) for i in range(args.batch_size)]
        batch = collate_sparse([item.voxels for item in selected])
        config = yaml.safe_load(args.config.read_text())
        if args.neck_mode:
            config["neck_mode"] = args.neck_mode
        model = YOLOPro3DFeatureExtractor(batch.feature_names, **config).to(device)
        model.train(args.check_backward or args.check_optimizer)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        output = model(batch, cad_context=tuple(item.cad for item in selected))
        levels = {**output.backbone_features, **output.neck_features}
        if not all(torch.isfinite(level.tensor.features).all() for level in levels.values()):
            raise ValueError("nonfinite output features")
        backward = args.check_backward or args.check_optimizer
        if backward:
            loss = sum(level.tensor.features.square().mean() for level in levels.values())
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                raise ValueError("missing or nonfinite gradients")
        if args.check_optimizer:
            before = next(model.parameters()).detach().clone()
            optimizer.step()
            if torch.equal(before, next(model.parameters()).detach()):
                raise ValueError("optimizer did not update the first parameter")
        report.update(
            status="passed", config=config, device=str(device), batch_size=batch.batch_size,
            input_features=list(batch.feature_names), input_voxels=len(batch.features),
            input_points=sum(len(item.cloud.xyz) for item in selected),
            parameter_count=sum(p.numel() for p in model.parameters()),
            backward=backward, optimizer=args.check_optimizer,
            levels={name: {"channels": level.channels, "stride": level.stride,
                           "spatial_shape": level.spatial_shape,
                           "active_voxels": len(level.tensor.features)}
                    for name, level in levels.items()},
        )
        print(json.dumps(report, indent=2))
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        print(f"Backbone validation failed: {exc}", file=sys.stderr)
    if args.output_report:
        args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
