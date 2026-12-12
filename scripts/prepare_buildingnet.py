#!/usr/bin/env python3
"""Prepare BuildingNet v1 point annotations for dimensionless pilot inspection."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.datasets.buildingnet import load_building
from yolo_pro3d.datasets.splits import validate_building_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='train')
    parser.add_argument('--max-buildings', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if (args.output_dir.exists() and not args.resume) or args.max_buildings < 1:
        parser.error('output directory must be new unless resuming, and max-buildings positive')
    split_dir = args.dataset_root / 'extracted/splits'
    partitions = {split: [line.strip() for line in (split_dir / (split + '_split.txt')).read_text().splitlines() if line.strip()]
                  for split in ('train', 'val', 'test')}
    validate_building_splits(partitions)
    names = partitions[args.split][:args.max_buildings]
    if not names:
        raise ValueError('selected split is empty')
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    inventory_path = args.output_dir / 'inventory.json'
    records = json.loads(inventory_path.read_text())['samples'] if args.resume and inventory_path.exists() else []
    existing = {record['building_id']: record for record in records}
    if any(record['split'] != args.split or record['building_id'] not in names for record in records):
        raise ValueError('existing inventory differs from requested split or building selection')
    for name in names:
        if name in existing:
            output = args.output_dir / existing[name]['data']
            if hashlib.sha256(output.read_bytes()).hexdigest() != existing[name].get('sha256'):
                raise ValueError(f'{name}: existing output fingerprint does not match inventory')
            print(name, 'verified existing', flush=True)
            continue
        sample = load_building(args.dataset_root, name)
        output = args.output_dir / (name + '.npz')
        if output.exists():
            raise ValueError(f'{output} exists without a verified inventory record')
        np.savez_compressed(output, **{key: value for key, value in sample.items() if key != 'component_labels'})
        record = {'building_id': name, 'split': args.split, 'protocol': 'BUILDINGNET_DERIVED',
                  'observation_origin': 'complete_model_surface_sample', 'coordinate_unit': 'unknown',
                  'point_count': len(sample['xyz']), 'mapped_point_count': int(np.sum(sample['semantic'] >= 0)),
                  'component_count': len(sample['component_labels']), 'component_labels': sample['component_labels'],
                  'physical_volume_supervision': 'unavailable', 'data': output.name,
                  'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
        records.append(record)
        temporary = inventory_path.with_suffix('.json.partial')
        temporary.write_text(json.dumps({'samples': records}, indent=2) + '\n')
        temporary.replace(inventory_path)
        print(name, record['point_count'], record['mapped_point_count'], flush=True)


if __name__ == '__main__':
    main()
