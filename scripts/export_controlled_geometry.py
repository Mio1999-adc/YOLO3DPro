#!/usr/bin/env python3
"""Export oracle-assisted object geometry for later algorithm-only tests."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory already exists")
    import numpy as np
    from yolo_pro3d.alignment import prism_from_points
    from yolo_pro3d.manifest import read_manifest
    from yolo_pro3d.pipeline import prepare_sample
    args.output_dir.mkdir(parents=True)
    for index, original in enumerate(read_manifest(args.manifest, args.dataset_root)):
        sample = prepare_sample(original)
        semantic = sample.targets.segmentation.point_semantic
        instances = sample.targets.segmentation.point_instance
        arrays, objects = {}, []
        for instance in np.unique(instances[instances >= 0]):
            mask = instances == instance
            points = sample.cloud.xyz[mask]
            prism = prism_from_points(str(instance), points, sample.cloud.coordinates.model)
            arrays[f"points_{instance}"] = points
            arrays[f"original_indices_{instance}"] = sample.cloud.retained_indices[mask]
            objects.append({"oracle_instance_id": int(instance), "semantic_class": int(semantic[mask][0]),
                            "count": len(points), "prism_center": prism.center.tolist(),
                            "prism_dimensions": prism.dimensions.tolist(), "prism_rotation": prism.rotation.tolist(),
                            "prism_valid": prism.valid, "orientation_ambiguous": prism.orientation_ambiguous})
        name = f"sample_{index:04d}"
        np.savez_compressed(args.output_dir / (name + ".npz"), **arrays)
        payload = {"mode": "controlled_oracle_ground_truth", "sample_id": original.sample_id,
                   "frame": sample.cloud.coordinates.model.name, "unit": sample.cloud.coordinates.model.unit.value,
                   "objects": objects, "scan_to_cad": None if sample.model_to_cad is None else sample.model_to_cad.matrix.tolist()}
        (args.output_dir / (name + ".json")).write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
