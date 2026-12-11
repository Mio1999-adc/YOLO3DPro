#!/usr/bin/env python3
"""Generate deterministic, small synthetic Phase 1 fixtures."""

import json
from pathlib import Path

import numpy as np
import trimesh

DESTINATION = Path(__file__).resolve().parents[1] / "tests/fixtures/construction"


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    # Progress and visibility are independent. The occluded object is complete.
    states = [
        ("complete", 0, 1.0, 1.0, 1),
        ("partial", 3, 0.5, 0.5, 2),
        ("unbuilt", 6, 0.0, 0.0, 1),
        ("occluded", 9, 1.0, 0.0, 2),
    ]
    chunks = []
    vertex_offset = 0
    for name, x, _, _, _ in states:
        mesh = trimesh.creation.box(extents=[1, 1, 1])
        mesh.apply_translation([x, 0, 0])
        vertices = "".join(f"v {v[0]} {v[1]} {v[2]}\n" for v in mesh.vertices)
        faces = "".join(
            f"f {f[0] + vertex_offset + 1} {f[1] + vertex_offset + 1} {f[2] + vertex_offset + 1}\n"
            for f in mesh.faces
        )
        chunks.append(f"o {name}\n" + vertices + faces)
        vertex_offset += len(mesh.vertices)
    (DESTINATION / "design.obj").write_text("\n".join(chunks), encoding="utf-8")
    # Integer translations preserve a known scan-to-CAD transform.
    points = []
    classes = []
    instances = []
    for index, (_, x, _, visibility, class_id) in enumerate(states):
        if not visibility:
            continue
        local = np.array([[-.4, -.4, 0], [.4, -.4, 0], [-.4, .4, 0], [.4, .4, 0]])
        if visibility < 1:
            local = local[:2]
        local[:, 0] += x
        local += [10, 20, 0]
        points.extend(local.tolist())
        classes.extend([class_id] * len(local))
        instances.extend([index] * len(local))
    with (DESTINATION / "scan.csv").open("w", encoding="utf-8") as stream:
        stream.write("x,y,z\n")
        for row in points:
            stream.write(",".join(map(str, row)) + "\n")
    transform = [[1, 0, 0, -10], [0, 1, 0, -20], [0, 0, 1, 0], [0, 0, 0, 1]]
    pair = {"cad": {"path": "design.obj", "frame": "cad", "unit": "m"},
            "uav": {"path": "scan.csv", "frame": "scan", "unit": "m"}}
    labels = {
        "detections": [{"class_id": 1, "center": [10, 20, 0], "size": [1, 1, 1],
                        "component_id": "complete"}],
        "segmentation": {"class_ids": classes, "instance_ids": instances},
        "progress": [{"component_id": name, "fraction": progress} for name, _, progress, _, _ in states],
    }
    manifest = {"schema_version": 1, "samples": [
        {"id": "labeled", **pair, "labels": labels},
        {"id": "unlabeled", **pair},
    ]}
    (DESTINATION / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (DESTINATION / "state.json").write_text(json.dumps(
        {"description": "Synthetic construction state and independent observation visibility",
         "components": [{"id": n, "progress": p, "visibility": v, "class_id": c}
                        for n, _, p, v, c in states],
         "scan_to_cad_ground_truth": transform}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
