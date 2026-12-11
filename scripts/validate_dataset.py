#!/usr/bin/env python3
"""Validate a YOLO-Pro3D dataset on CPU and optionally write a JSON report."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--config", type=Path)
    for name in ("geometry", "annotations", "alignment", "voxelization"):
        parser.add_argument(f"--check-{name}", action="store_true")
    parser.add_argument("--output-report", type=Path)
    args = parser.parse_args()
    full = args.config is not None or args.output_report is not None or any(
        getattr(args, f"check_{name}") for name in ("geometry", "annotations", "alignment", "voxelization")
    )
    report = {"status": "failed", "sample_count": 0, "cad_component_count": 0,
              "original_points": 0, "processed_points": 0, "occupied_voxels": 0,
              "samples": [], "warnings": [], "errors": []}
    try:
        from yolo_pro3d.manifest import read_manifest
        if full:
            from yolo_pro3d.pipeline import DatasetConfig, prepare_sample, read_dataset_config, validate_prepared
            from yolo_pro3d.alignment import alignment_diagnostics
            config = read_dataset_config(args.config) if args.config else DatasetConfig()
        for sample in read_manifest(args.manifest, args.dataset_root, allow_nonfinite_xyz=full):
            item = {"id": sample.sample_id, "cad_component_count": len(sample.cad.components),
                    "original_points": len(sample.uav.xyz)}
            if full:
                try:
                    prepared = prepare_sample(sample, config)
                    validate_prepared(prepared)
                except ValueError as exc:
                    raise ValueError(f"{sample.sample_id}: {exc}") from exc
                cloud, voxels, targets = prepared.cloud, prepared.voxels, prepared.targets
                alignment = prepared.alignment
                diagnostics = None
                if alignment.initial_pose.transform is not None:
                    import numpy as np
                    cad_points = np.concatenate([component.surface_points for component in alignment.components])
                    diagnostics = alignment_diagnostics(
                        cad_points, cloud.xyz, prepared.cad.working_frame,
                        cloud.coordinates.model, alignment.initial_pose.transform, 0.05,
                    )
                item.update(
                    processed_points=len(cloud.xyz), removed=vars(cloud.report),
                    occupied_voxels=len(voxels.features), feature_dimension=voxels.features.shape[1],
                    spatial_shape=list(voxels.spatial_shape),
                    detection_count=None if targets.detections is None else len(targets.detections),
                    usable_detections=int(targets.detection_valid.sum()),
                    semantic_available=targets.segmentation.semantic_available,
                    instance_available=targets.segmentation.instance_available,
                    missing_semantic_voxels=int((~targets.segmentation.voxel_semantic_valid).sum()),
                    missing_instance_voxels=int((~targets.segmentation.voxel_instance_valid).sum()),
                    progress_available=int(targets.progress_valid.sum()),
                    missing_progress=int((~targets.progress_valid).sum()),
                    prisms=[{"component_id": x.component_id, "dimensions": x.prism.dimensions.tolist(),
                             "valid": x.prism.valid, "orientation_ambiguous": x.prism.orientation_ambiguous}
                            for x in alignment.components],
                    transform_provenance=alignment.initial_pose.provenance,
                    transform_valid=True if alignment.initial_pose.transform is not None else None,
                    alignment_diagnostics=diagnostics,
                    warnings=list(alignment.warnings),
                )
                report["warnings"].extend(f"{sample.sample_id}: {x}" for x in alignment.warnings)
                print(f"{sample.sample_id}: {len(cloud.xyz)} retained points, "
                      f"{len(voxels.features)} occupied voxels, shape {voxels.spatial_shape}")
            else:
                print(f"{sample.sample_id}: {len(sample.cad.components)} CAD component(s), "
                      f"{len(sample.uav.xyz)} UAV point(s)")
            report["samples"].append(item)
            report["sample_count"] = len(report["samples"])
            report["cad_component_count"] += item["cad_component_count"]
            report["original_points"] += item["original_points"]
            report["processed_points"] += item.get("processed_points", 0)
            report["occupied_voxels"] += item.get("occupied_voxels", 0)
        report["sample_count"] = len(report["samples"])
        report["status"] = "passed"
        print(f"Validated {report['sample_count']} sample(s).")
    except (ValueError, OSError, ImportError) as exc:
        report["errors"].append(str(exc))
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
    if args.output_report:
        try:
            args.output_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        except (OSError, ValueError) as exc:
            print(f"Cannot write report: {exc}", file=sys.stderr)
            return 1
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
