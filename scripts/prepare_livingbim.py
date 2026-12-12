#!/usr/bin/env python3
"""Inspect real LivingBIM segmented files and optional IFC reference geometry."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.datasets.livingbim import read_segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segments', type=Path, nargs='+', required=True)
    parser.add_argument('--ifc', type=Path)
    parser.add_argument('--max-components', type=int, default=10)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() or args.max_components < 1:
        parser.error('output directory must be new and max-components positive')
    segments = [read_segment(path) for path in args.segments]
    ifc = None
    if args.ifc:
        from yolo_pro3d.datasets.ifc_geometry import read_ifc
        ifc = read_ifc(args.ifc, max_components=args.max_components)
    args.output_dir.mkdir(parents=True)
    np.savez_compressed(args.output_dir / 'segments.npz', **{
        f'{index}_{key}': segment[key] for index, segment in enumerate(segments)
        for key in ('xyz', 'rgb', 'intensity')})
    metadata = {'protocol': 'LIVINGBIM_NATIVE', 'facility_id': 'LivingBIM', 'frame': 'native_unknown',
                'unit': 'unverified', 'progress_supervision': 'unavailable', 'segments': [
                    {'source': str(path.resolve()), 'object_id': item['object_id'], 'source_class': item['source_class'],
                     'semantic_id': item['semantic_id'], 'points': len(item['xyz'])}
                    for path, item in zip(args.segments, segments)]}
    if ifc is not None:
        arrays = {}
        records = []
        for index, component in enumerate(ifc['components']):
            mesh = component['mesh']
            arrays[f'{index}_vertices_m'] = mesh.vertices
            arrays[f'{index}_faces'] = mesh.faces
            records.append({'guid': component['guid'], 'ifc_class': component['ifc_class'], 'name': component['name'],
                            'watertight': bool(mesh.is_watertight), 'volume_m3': float(mesh.volume) if mesh.is_volume else None})
        np.savez_compressed(args.output_dir / 'ifc_components.npz', **arrays)
        metadata['ifc'] = {'source': str(args.ifc.resolve()), 'schema': ifc['schema'],
                           'ifc_unit_to_metres': ifc['source_to_metres'], 'components': records, 'errors': ifc['errors'],
                           'geometry_frame': 'ifc_world', 'point_cloud_transform': None}
    (args.output_dir / 'inventory.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    print(json.dumps(metadata, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
