#!/usr/bin/env python3
"""Compute small scene-disjoint diagnostic metrics for Phase 3 predictions."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--confidence-threshold", type=float, default=.5)
    parser.add_argument("--iou-threshold", type=float, default=.25)
    parser.add_argument("--grouping-radius", type=float, default=.5, help="instance grouping radius in working-frame units")
    parser.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from yolo_pro3d.manifest import read_manifest
    from yolo_pro3d.pipeline import prepare_sample, read_dataset_config, DatasetConfig
    from yolo_pro3d.models.dataset import collate_inference
    from yolo_pro3d.perception.boxes import oriented_iou
    from yolo_pro3d.perception.model import YOLOPro3DPerception
    from yolo_pro3d.perception.postprocess import decode_scene
    from yolo_pro3d.perception.checkpoint import validate_geometry_protocol
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = YOLOPro3DPerception(checkpoint["feature_names"], **checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    gt_boxes = pred_boxes = matched_boxes = correct = semantic_total = 0
    instance_gt = instance_pred = instance_matched = 0
    prism_valid = prism_invalid = associated = unmatched = 0
    class_intersection = np.zeros(checkpoint["config"]["semantic_classes"], dtype=np.int64)
    class_union = class_intersection.copy()
    box_ious, center_errors, dimension_errors, rotation_errors, mask_ious = [], [], [], [], []
    dataset_config = read_dataset_config(args.dataset_config) if args.dataset_config else DatasetConfig()
    samples = [prepare_sample(sample, dataset_config) for sample in read_manifest(args.manifest, args.dataset_root)]
    for sample in samples:
        validate_geometry_protocol(checkpoint, sample)
        inputs = collate_inference([sample.inference_inputs()])
        with torch.no_grad():
            prediction = model(inputs)
            scene = decode_scene(prediction, confidence_threshold=args.confidence_threshold, max_candidates=50,
                                 grouping_radius=args.grouping_radius)
        truth = [box for box, valid in zip(sample.targets.detections or (), sample.targets.detection_valid) if valid]
        detection_available = sample.targets.detections is not None
        gt_boxes += len(truth)
        pred_boxes += len(scene.detections) if detection_available else 0
        pairs = []
        for i, predicted in enumerate(scene.detections if detection_available else ()):
            for j, actual in enumerate(truth):
                if predicted.class_id != actual.class_id:
                    continue
                rotation = np.eye(3) if actual.orientation is None else actual.orientation
                iou = oriented_iou(predicted.center, predicted.dimensions, predicted.rotation,
                                   actual.center, actual.size, rotation)
                if iou >= args.iou_threshold:
                    pairs.append((iou, i, j))
        used_pred, used_truth = set(), set()
        for iou, i, j in sorted(pairs, reverse=True):
            if i in used_pred or j in used_truth:
                continue
            used_pred.add(i); used_truth.add(j)
            p, t = scene.detections[i], truth[j]
            r = np.eye(3) if t.orientation is None else t.orientation
            center_errors.append(float(np.linalg.norm(p.center - t.center)))
            dimension_errors.append(float(np.linalg.norm(p.dimensions - t.size)))
            # Minimum over cuboid-equivalent 180-degree local-axis flips.
            angles = []
            for signs in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
                relative = p.rotation.T @ (r * np.asarray(signs)[None, :])
                angles.append(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
            rotation_errors.append(float(min(angles)))
            box_ious.append(iou)
        matched_boxes += len(used_truth)
        point = prediction.points[0]
        processed = sample.cloud.original_to_filtered[point.original_indices.cpu().numpy()]
        sem_truth = sample.targets.segmentation.point_semantic[processed]
        inst_truth = sample.targets.segmentation.point_instance[processed]
        sem_pred, inst_pred = scene.semantic_classes[0], scene.instance_ids[0]
        valid = sem_truth >= 0
        correct += int(np.sum(sem_pred[valid] == sem_truth[valid])); semantic_total += int(valid.sum())
        for class_id in range(len(class_union)):
            class_intersection[class_id] += np.sum(valid & (sem_truth == class_id) & (sem_pred == class_id))
            class_union[class_id] += np.sum(valid & ((sem_truth == class_id) | (sem_pred == class_id)))
        instance_available = sample.targets.segmentation.instance_available
        gt_ids = np.unique(inst_truth[(inst_truth >= 0) & (sem_truth > 0)]) if instance_available else []
        pred_ids = np.unique(inst_pred[(inst_pred >= 0) & valid]) if instance_available else []
        instance_gt += len(gt_ids); instance_pred += len(pred_ids)
        pairs = []
        for predicted_id in pred_ids:
            mask = (inst_pred == predicted_id) & valid
            for actual_id in gt_ids:
                truth_mask = inst_truth == actual_id
                if len(np.unique(sem_pred[mask])) != 1 or sem_pred[mask][0] != sem_truth[truth_mask][0]:
                    continue
                union = np.sum(mask | truth_mask)
                iou = float(np.sum(mask & truth_mask) / union) if union else 0
                if iou >= args.iou_threshold:
                    pairs.append((iou, int(predicted_id), int(actual_id)))
        used_pred, used_truth = set(), set()
        for iou, i, j in sorted(pairs, reverse=True):
            if i not in used_pred and j not in used_truth:
                used_pred.add(i); used_truth.add(j); mask_ious.append(iou)
        instance_matched += len(used_truth)
        prism_valid += sum(obj.prism.valid for obj in scene.objects)
        prism_invalid += sum(not obj.prism.valid for obj in scene.objects)
        associated += sum(obj.detection is not None for obj in scene.objects)
        unmatched += len(scene.unmatched_detections) + sum(obj.detection is None for obj in scene.objects)
    mean = lambda x: float(np.mean(x)) if x else None
    per_class = [float(a / b) if b else None for a, b in zip(class_intersection, class_union)]
    complete = all(sample.original.detection_complete for sample in samples)
    units = sorted({sample.cloud.coordinates.model.unit.value for sample in samples})
    report = {"samples": len(samples), "iou_threshold": args.iou_threshold, "coordinate_units": units,
              "detection_annotations_complete": complete,
              "detection": {"ground_truth": gt_boxes, "predicted": pred_boxes, "matched": matched_boxes,
                            "precision": (matched_boxes / pred_boxes if pred_boxes else 0) if complete else None,
                            "recall": matched_boxes / gt_boxes if gt_boxes else None,
                            "mean_iou": mean(box_ious), "mean_center_error": mean(center_errors),
                            "mean_dimension_error": mean(dimension_errors), "mean_orientation_error_radians": mean(rotation_errors)},
              "semantic": {"point_count": semantic_total, "accuracy": correct / semantic_total if semantic_total else None,
                           "per_class_iou": per_class, "mean_iou": mean([x for x in per_class if x is not None])},
              "instance": {"ground_truth": instance_gt, "predicted": instance_pred, "matched": instance_matched,
                           "precision": instance_matched / instance_pred if instance_pred else 0,
                           "recall": instance_matched / instance_gt if instance_gt else None, "mean_mask_iou": mean(mask_ious)},
              "geometry": {"valid_prisms": prism_valid, "invalid_prisms": prism_invalid,
                           "associated": associated, "unmatched_predictions": unmatched}}
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
