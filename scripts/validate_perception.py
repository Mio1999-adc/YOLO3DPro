#!/usr/bin/env python3
"""Validate Phase 3 joint dataset execution and write a JSON report."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/perception.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()
    report = {"status": "failed", "errors": []}
    try:
        import torch
        import yaml
        from yolo_pro3d.manifest import read_manifest
        from yolo_pro3d.pipeline import prepare_sample
        from yolo_pro3d.models.dataset import collate_inference
        from yolo_pro3d.perception.model import YOLOPro3DPerception
        from yolo_pro3d.perception.losses import multitask_loss
        from yolo_pro3d.perception.postprocess import decode_scene
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        samples = [prepare_sample(sample) for sample in read_manifest(args.manifest, args.dataset_root)]
        batch = collate_inference([sample.inference_inputs() for sample in samples])
        config = yaml.safe_load(args.config.read_text())
        model = YOLOPro3DPerception(batch.voxels.feature_names, **config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        prediction = model(batch)
        total, parts, counts = multitask_loss(prediction, samples, config["num_classes"])
        if not torch.isfinite(total):
            raise ValueError("nonfinite joint loss")
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError("missing or nonfinite gradients")
        optimizer.step()
        model.eval()
        with torch.no_grad():
            scene = decode_scene(model(batch))
        report.update(status="passed", samples=len(samples), detections=len(scene.detections),
                      objects=len(scene.objects), counts=counts, total_loss=float(total.detach()),
                      losses={name: float(value.detach()) for name, value in parts.items()}, device=str(device))
        print(json.dumps(report, indent=2))
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        print(f"Validation failed: {exc}", file=sys.stderr)
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
