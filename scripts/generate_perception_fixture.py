#!/usr/bin/env python3
"""Create deterministic scene-disjoint construction geometry for Phase 3 checks."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    manifests = {"train": [], "heldout": []}
    for scene in range(6):
        split = "train" if scene < 4 else "heldout"
        rng = np.random.default_rng(2100 + scene)
        chunks, points, semantic, instance, detections = [], [], [], [], []
        shift = np.array([scene * .07, scene * .03, 0])
        specs = [
            ("beam_a", 1, np.array([0., 0., 0.]), np.array([1.4, .5, .5])),
            ("beam_b", 1, np.array([2., 0., 0.]), np.array([1.1, .4, .6])),
            ("column", 2, np.array([1., 2., 0.]), np.array([.5, .5, 1.5])),
            ("occluded", 2, np.array([4., 2., 0.]), np.array([.5, .5, 1.])),
        ]
        if split == "heldout":
            # A different layout and dimensions, not a resampling of a train scene.
            specs = [
                ("beam_a", 1, np.array([-.5, 1., .2]), np.array([1.2, .6, .4])),
                ("beam_b", 1, np.array([1.6, -1., .4]), np.array([1.6, .5, .5])),
                ("column", 2, np.array([2.8, 1.6, .3]), np.array([.6, .4, 1.2])),
                ("occluded", 2, np.array([4., -1., 0.]), np.array([.4, .6, 1.3])),
            ]
        offset = 0
        for index, (name, class_id, center, size) in enumerate(specs):
            angles = [0.08 * (scene + 1), .04 * (index + 1), .13 * (scene + index)]
            matrix = trimesh.transformations.euler_matrix(*angles)
            rotation = matrix[:3, :3]
            mesh = trimesh.creation.box(extents=size)
            mesh.apply_transform(matrix)
            mesh.apply_translation(center + shift)
            vertices = "".join(f"v {x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in mesh.vertices)
            faces = "".join(f"f {a+offset+1} {b+offset+1} {c+offset+1}\n" for a, b, c in mesh.faces)
            chunks.append(f"o {name}\n" + vertices + faces)
            offset += len(mesh.vertices)
            if name == "occluded":
                continue
            # Partial visible surface, sampled on the local +Z face.
            xy = rng.uniform(-.5, .5, size=(32, 2)) * size[:2]
            local = np.column_stack((xy, np.full(len(xy), size[2] / 2)))
            observation = local @ rotation.T + center + shift
            points.extend(observation.tolist())
            semantic.extend([class_id] * len(observation))
            instance.extend([index] * len(observation))
            detections.append({"class_id": class_id, "center": (center + shift).tolist(),
                               "size": size.tolist(), "orientation": rotation.tolist(),
                               "component_id": name})
        background = rng.uniform([-2, -2, -1], [5, 4, -0.8], size=(12, 3))
        points.extend(background.tolist())
        semantic.extend([0] * len(background))
        instance.extend([-1] * len(background))
        obj, scan = f"scene_{scene}.obj", f"scan_{scene}.csv"
        (root / obj).write_text("\n".join(chunks), encoding="utf-8")
        np.savetxt(root / scan, np.asarray(points), delimiter=",", header="x,y,z", comments="", fmt="%.9f")
        # Evaluation-only construction truth. CAD and observation coordinates
        # are generated in the same numeric basis, with different frame IDs.
        truth = {"mode": "controlled_oracle_ground_truth", "scan_to_cad": np.eye(4).tolist(),
                 "component_ids": [name for name, _, _, _ in specs], "occluded_component": "occluded"}
        (root / f"scene_{scene}_truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
        manifests[split].append({"id": f"scene-{scene}",
            "cad": {"path": obj, "frame": "cad", "unit": "m"},
            "uav": {"path": scan, "frame": "scan", "unit": "m"},
            "labels": {"detections": detections,
                       "segmentation": {"class_ids": semantic, "instance_ids": instance}}})
    for split, samples in manifests.items():
        (root / f"{split}.json").write_text(json.dumps({"schema_version": 1, "samples": samples}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("output directory must be new or empty")
    generate(args.output_dir)


if __name__ == "__main__":
    main()
