#!/usr/bin/env python3
"""Run annotation-free feature inference and save predicted observation geometry."""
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
    parser.add_argument("--nms-threshold", type=float, default=.25)
    parser.add_argument("--grouping-radius", type=float, default=.5)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory already exists")
    import numpy as np
    import torch
    from yolo_pro3d.manifest import read_manifest
    from yolo_pro3d.pipeline import prepare_sample, read_dataset_config, DatasetConfig
    from yolo_pro3d.models.dataset import collate_inference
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
    args.output_dir.mkdir(parents=True)
    dataset_config = read_dataset_config(args.dataset_config) if args.dataset_config else DatasetConfig()
    for index, sample in enumerate(read_manifest(args.manifest, args.dataset_root)):
        prepared = prepare_sample(sample, dataset_config)
        validate_geometry_protocol(checkpoint, prepared)
        inputs = collate_inference([prepared.inference_inputs()])
        with torch.no_grad():
            prediction = model(inputs)
            scene = decode_scene(prediction, confidence_threshold=args.confidence_threshold,
                                 nms_threshold=args.nms_threshold, grouping_radius=args.grouping_radius)
        objects = []
        arrays = {"semantic": scene.semantic_classes[0], "instances": scene.instance_ids[0],
                  "original_point_indices": prediction.points[0].original_indices.cpu().numpy()}
        for item in scene.objects:
            prefix = f"instance_{item.instance_id}"
            arrays[prefix + "_points"] = item.points
            arrays[prefix + "_indices"] = item.original_point_indices
            arrays[prefix + "_features"] = item.pooled_features
            objects.append({"instance_id": item.instance_id, "class_id": item.class_id,
                            "segmentation_confidence": item.segmentation_confidence,
                            "detection_confidence": None if item.detection is None else item.detection.score,
                            "predicted_box": None if item.detection is None else {
                                "center": item.detection.center.tolist(),
                                "dimensions": item.detection.dimensions.tolist(),
                                "rotation": item.detection.rotation.tolist()},
                            "point_count": len(item.points), "centroid": item.centroid.tolist(),
                            "prism_center": item.prism.center.tolist(), "prism_dimensions": item.prism.dimensions.tolist(),
                            "prism_rotation": item.prism.rotation.tolist(), "prism_valid": item.prism.valid})
        detections = [{"class_id": box.class_id, "score": box.score, "center": box.center.tolist(),
                       "dimensions": box.dimensions.tolist(), "rotation": box.rotation.tolist()} for box in scene.detections]
        name = f"sample_{index:04d}"
        (args.output_dir / (name + ".json")).write_text(json.dumps(
            {"sample_id": sample.sample_id, "frame": prepared.cloud.coordinates.model.name,
             "unit": prepared.cloud.coordinates.model.unit.value, "detections": detections,
             "objects": objects, "unmatched_detection_count": len(scene.unmatched_detections)}, indent=2) + "\n")
        np.savez_compressed(args.output_dir / (name + ".npz"), **arrays)
    return 0


if __name__ == "__main__":
    sys.exit(main())
