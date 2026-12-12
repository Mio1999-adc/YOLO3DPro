#!/usr/bin/env python3
"""Prepare one explicitly specified BIMNet-format scene for semantic inspection."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.datasets.bimnet import building_identity, load_native_points
from yolo_pro3d.datasets.taxonomy import CLASSES, TAXONOMY_VERSION
from yolo_pro3d.geometry import validate_matrix
from yolo_pro3d.loaders import load_cad
from yolo_pro3d.manifest import read_manifest
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit
from yolo_pro3d.sddpm.matching import validated_volume


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan', type=Path, required=True, help='native x y z r g b label text file')
    parser.add_argument('--components', type=Path, required=True, help='directory containing individual OBJ components')
    parser.add_argument('--scan-id', required=True)
    parser.add_argument('--unit', required=True, choices=('m', 'cm', 'mm', 'ft', 'in'), help='verified native unit of both assets')
    parser.add_argument('--scan-to-reference', type=Path, help='optional 4x4 scan-to-OBJ matrix, stored separately for evaluation')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('output directory already exists')
    if Path(args.scan_id).name != args.scan_id:
        parser.error('scan ID must be a single path component')
    building = building_identity(args.scan_id)
    points, colors, source_labels, labels = load_native_points(args.scan)
    paths = sorted(args.components.glob('*.obj'))
    if not paths:
        parser.error('components directory must contain OBJ files')
    pose = None
    if args.scan_to_reference:
        pose = validate_matrix(np.loadtxt(args.scan_to_reference), rigid=True)
    frame = CoordinateFrame('reference', CoordinateUnit(args.unit))
    scene = trimesh.Scene()
    names = set()
    component_records = []
    for path in paths:
        design = load_cad(path, frame)
        for component in design.components:
            name = path.stem if len(design.components) == 1 else f'{path.stem}/{component.component_id}'
            if name in names:
                raise ValueError(f'duplicate component identifier: {name}')
            names.add(name)
            mesh = component.mesh.copy()
            if component.local_to_cad is not None:
                mesh.apply_transform(component.local_to_cad)
            scene.add_geometry(mesh, node_name=name, geom_name=name)
            volume = validated_volume(np.asarray(mesh.vertices), np.asarray(mesh.faces))
            component_records.append({'component_id': name, 'source_obj': str(path.resolve()),
                                      'surface_area_native_squared': float(mesh.area),
                                      'volume_native_cubed': volume,
                                      'volume_status': 'geometry_validated_unit_unverified' if volume is not None else 'unavailable'})
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'reference.glb').write_bytes(scene.export(file_type='glb'))
    np.savetxt(args.output_dir / 'observation.csv', np.column_stack((points, colors)),
               delimiter=',', header='x,y,z,r,g,b', comments='', fmt='%.10g')
    np.savez_compressed(args.output_dir / 'source_labels.npz', semantic=source_labels)
    manifest = {'schema_version': 1, 'samples': [{'id': args.scan_id,
                 'cad': {'path': 'reference.glb', 'frame': 'reference', 'unit': args.unit},
                 'uav': {'path': 'observation.csv', 'frame': 'scan', 'unit': args.unit},
                 'labels': {'segmentation': {'class_ids': labels.tolist()}}}]}
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if pose is not None:
        (args.output_dir / 'evaluation_transform.json').write_text(json.dumps({
            'source_frame': 'scan', 'target_frame': 'reference', 'unit': args.unit,
            'matrix': pose.tolist(), 'provenance': 'provided_scan_to_obj'}, indent=2) + '\n')
    metadata = {'protocol': 'BIMNET_NATIVE', 'scan_id': args.scan_id, 'building_id': building,
                'source_scan': str(args.scan.resolve()), 'source_components': str(args.components.resolve()),
                'component_ids': sorted(names), 'source_unit': args.unit, 'taxonomy_version': TAXONOMY_VERSION,
                'components': component_records,
                'classes': list(CLASSES), 'points': len(points), 'unmapped_points': int((labels < 0).sum()),
                'completion_supervision': 'unavailable', 'transform_file': 'evaluation_transform.json' if pose is not None else None}
    (args.output_dir / 'provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    loaded = list(read_manifest(args.output_dir / 'manifest.json'))
    if len(loaded[0].cad.components) != len(names):
        raise ValueError('exported CAD component count changed; inspect the generated files')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
