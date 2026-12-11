#!/usr/bin/env python3
"""Inspect detection predictions specifically at assigned synthetic training sites."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from yolo_pro3d.manifest import read_manifest
    from yolo_pro3d.pipeline import prepare_sample
    from yolo_pro3d.models.dataset import collate_inference
    from yolo_pro3d.perception.assignment import assign_targets
    from yolo_pro3d.perception.boxes import decode_boxes, oriented_iou
    from yolo_pro3d.perception.model import YOLOPro3DPerception
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = YOLOPro3DPerception(state["feature_names"], **state["config"]).to(device).eval()
    model.load_state_dict(state["model"])
    scores, ious, errors = [], [], []
    for original in read_manifest(args.manifest):
        sample = prepare_sample(original)
        with torch.no_grad():
            pred = model(collate_inference([sample.inference_inputs()]))
            detection = pred.detection
            target = assign_targets(detection.levels, [sample.targets], state["config"]["num_classes"])
            mask = target.classes >= 0
            rows = torch.nonzero(mask, as_tuple=False).flatten()
            scores.extend(torch.sigmoid(detection.logits[rows, target.classes[rows]]).cpu().tolist())
            center, size, rotation = decode_boxes(detection.anchors[mask], detection.spacing[mask], detection.boxes[mask])
            for c, s, r, gt_c, gt_s, gt_r in zip(center.cpu().numpy(), size.cpu().numpy(), rotation.cpu().numpy(),
                                                   target.centers[mask].cpu().numpy(), target.dimensions[mask].cpu().numpy(),
                                                   target.rotations[mask].cpu().numpy()):
                ious.append(oriented_iou(c, s, r, gt_c, gt_s, gt_r))
                errors.append(float(np.linalg.norm(c - gt_c)))
    report = {"positive_sites": len(scores), "mean_positive_score": float(np.mean(scores)) if scores else None,
              "mean_positive_iou": float(np.mean(ious)) if ious else None,
              "fraction_positive_iou_ge_025": float(np.mean(np.asarray(ious) >= .25)) if ious else None,
              "mean_positive_center_error": float(np.mean(errors)) if errors else None}
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
