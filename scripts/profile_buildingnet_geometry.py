#!/usr/bin/env python3
"""Inspect original BuildingNet OBJ component topology without repairing meshes."""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.datasets.buildingnet import SOURCE_TO_UNIFIED


def inspect(root, name):
    obj = root / 'extracted/OBJ_MODELS' / (name + '.obj')
    archive_root = root / 'extracted/model_data/obj'
    with zipfile.ZipFile(archive_root / 'faceindex_componentID.zip') as archive:
        raw_ranges = json.loads(archive.read(f'faceindex_componentID/{name}.json'))
    with zipfile.ZipFile(archive_root / 'component_labels.zip') as archive:
        labels = json.loads(archive.read(f'component_labels/{name}_label.json'))
    ranges = []
    for start, end_map in raw_ranges.items():
        if len(end_map) != 1:
            raise ValueError('each face interval must have exactly one end and component')
        end, component = next(iter(end_map.items()))
        ranges.append((int(start), int(end), str(component)))
    ranges.sort()
    if any(a < 0 or b < a for a, b, _ in ranges) or any(ranges[i][1] >= ranges[i + 1][0] for i in range(len(ranges) - 1)):
        raise ValueError('component face intervals overlap or are invalid')
    vertices, faces_by_component = [], {str(identifier): [] for identifier in labels}
    face_number, interval = 0, 0
    with obj.open(encoding='utf-8', errors='strict') as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'v':
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[0] == 'f':
                while interval < len(ranges) and face_number > ranges[interval][1]:
                    interval += 1
                if interval >= len(ranges) or face_number < ranges[interval][0]:
                    raise ValueError(f'face {face_number} is outside annotated intervals')
                indices = [int(value.split('/')[0]) for value in fields[1:]]
                if len(indices) < 3 or 0 in indices:
                    raise ValueError(f'face {face_number} is invalid')
                indices = [value - 1 if value > 0 else len(vertices) + value for value in indices]
                if any(value < 0 or value >= len(vertices) for value in indices):
                    raise ValueError(f'face {face_number} references invalid vertices')
                for index in range(1, len(indices) - 1):
                    faces_by_component[ranges[interval][2]].append([indices[0], indices[index], indices[index + 1]])
                face_number += 1
    if not ranges or face_number != ranges[-1][1] + 1:
        raise ValueError('OBJ face count and annotation ranges differ')
    vertices = np.asarray(vertices, dtype=float)
    if not np.isfinite(vertices).all():
        raise ValueError('OBJ has nonfinite vertices')
    records = []
    for identifier, source_class in labels.items():
        faces = np.asarray(faces_by_component[identifier], dtype=np.int64).reshape((-1, 3))
        if not len(faces):
            records.append({'id': identifier, 'source_class': source_class, 'faces': 0, 'eligible': False})
            continue
        indices, inverse = np.unique(faces, return_inverse=True)
        mesh = trimesh.Trimesh(vertices=vertices[indices], faces=inverse.reshape((-1, 3)), process=False)
        areas = mesh.area_faces
        degenerate = int(np.count_nonzero(~np.isfinite(areas) | (areas <= 1e-15)))
        eligible = bool(mesh.is_volume and degenerate == 0)
        repaired = mesh.copy()
        repaired.merge_vertices()
        repaired.remove_unreferenced_vertices()
        repaired_areas = repaired.area_faces
        repaired_degenerate = int(np.count_nonzero(~np.isfinite(repaired_areas) | (repaired_areas <= 1e-15)))
        repaired_eligible = bool(repaired.is_volume and repaired_degenerate == 0)
        records.append({'id': identifier, 'source_class': source_class,
                        'unified_class': SOURCE_TO_UNIFIED.get(source_class, -1), 'faces': len(faces),
                        'connected_bodies': int(mesh.body_count), 'watertight': bool(mesh.is_watertight),
                        'winding_consistent': bool(mesh.is_winding_consistent), 'degenerate_faces': degenerate,
                        'surface_area_normalized_squared': float(mesh.area),
                        'solid_volume_normalized_cubed': float(mesh.volume) if eligible else None,
                        'eligible': eligible,
                        'repair': {'operations': ['trimesh_merge_vertices_default_precision', 'remove_unreferenced_vertices'],
                                   'original_vertices': len(mesh.vertices), 'result_vertices': len(repaired.vertices),
                                   'surface_area_change': float(repaired.area - mesh.area),
                                   'watertight': bool(repaired.is_watertight),
                                   'winding_consistent': bool(repaired.is_winding_consistent),
                                   'degenerate_faces': repaired_degenerate,
                                   'solid_volume_normalized_cubed': float(repaired.volume) if repaired_eligible else None,
                                   'eligible': repaired_eligible}})
    return {'building_id': name, 'source_unit': 'normalized_scale_unverified',
            'source_obj': str(obj), 'source_face_count': face_number, 'components': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--building-id', action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    reports = [inspect(args.dataset_root, name) for name in args.building_id]
    args.output.write_text(json.dumps({'buildings': reports}, indent=2, allow_nan=False) + '\n')
    for report in reports:
        print(report['building_id'], 'components', len(report['components']),
              'eligible', sum(item['eligible'] for item in report['components']), flush=True)


if __name__ == '__main__':
    main()
