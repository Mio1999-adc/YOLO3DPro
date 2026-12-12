#!/usr/bin/env python3
"""Create normalized perception manifests from official BuildingNet point samples."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.alignment import prism_from_points
from yolo_pro3d.datasets.buildingnet import load_building
from yolo_pro3d.datasets.splits import validate_building_splits
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-id', action='append', required=True)
    parser.add_argument('--validation-id', action='append', required=True)
    parser.add_argument('--test-id', action='append', required=True)
    parser.add_argument('--point-budget', type=int, default=2048)
    parser.add_argument('--min-box-points', type=int, default=8)
    parser.add_argument('--max-boxes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists() or min(args.point_budget, args.min_box_points, args.max_boxes) < 1:
        parser.error('output must be new and budgets positive')
    split_dir = args.dataset_root / 'extracted/splits'
    official = {key: set((split_dir / f'{name}_split.txt').read_text().splitlines())
                for key, name in [('train', 'train'), ('validation', 'val'), ('test', 'test')]}
    validate_building_splits(official)
    selected = {'train': args.train_id, 'validation': args.validation_id, 'test': args.test_id}
    validate_building_splits(selected)
    for split, identifiers in selected.items():
        if len(identifiers) != len(set(identifiers)) or not set(identifiers) <= official[split]:
            raise ValueError(f'{split} sample IDs must be unique members of their official split')
    args.output_dir.mkdir(parents=True)
    frame = CoordinateFrame('buildingnet_observation', CoordinateUnit.NORMALIZED)
    for split, identifiers in selected.items():
        entries = []
        for index, identifier in enumerate(identifiers):
            item = load_building(args.dataset_root, identifier)
            rng = np.random.default_rng(args.seed + index)
            selection = np.sort(rng.choice(len(item['xyz']), min(args.point_budget, len(item['xyz'])), replace=False))
            points = item['xyz'][selection]
            semantic, instance = item['semantic'][selection], item['instance'][selection]
            instance = np.where(semantic >= 0, instance, -1)
            boxes = []
            for component in np.unique(instance[instance >= 0]):
                mask = instance == component
                ids, counts = np.unique(semantic[mask], return_counts=True)
                if len(ids) != 1 or counts[0] < args.min_box_points:
                    continue
                prism = prism_from_points(str(component), points[mask], frame)
                if not prism.valid:
                    continue
                boxes.append({'class_id': int(ids[0]), 'center': prism.center.tolist(),
                              'size': prism.dimensions.tolist(), 'orientation': prism.rotation.tolist(),
                              'object_id': str(component), 'support': int(counts[0])})
            boxes.sort(key=lambda box: (-box['support'], box['object_id']))
            for box in boxes:
                box.pop('support')
            boxes = boxes[:args.max_boxes]
            source = args.dataset_root / 'extracted/OBJ_MODELS' / (identifier + '.obj')
            if not source.is_file():
                raise ValueError(f'{identifier}: source OBJ is missing')
            shutil.copyfile(source, args.output_dir / (identifier + '.obj'))
            if 'rgb' in item:
                values = np.column_stack((points, item['rgb'][selection]))
                header = 'x,y,z,r,g,b'
            else:
                values, header = points, 'x,y,z'
            np.savetxt(args.output_dir / (identifier + '.csv'), values, delimiter=',', header=header, comments='')
            np.savez_compressed(args.output_dir / (identifier + '_source.npz'),
                                point_indices=selection, source_semantic=item['source_semantic'][selection],
                                source_instance=item['instance'][selection], face_id=item['face_id'][selection])
            entries.append({'id': identifier, 'protocol': 'BUILDINGNET_ORIGINAL_PERCEPTION',
                            'building_id': identifier, 'split': split, 'detection_complete': False,
                            'cad': {'path': identifier + '.obj', 'frame': 'buildingnet_reference', 'unit': 'normalized'},
                            'uav': {'path': identifier + '.csv', 'frame': frame.name, 'unit': 'normalized'},
                            'labels': {'detections': boxes, 'segmentation': {'class_ids': semantic.tolist(),
                                                                           'instance_ids': instance.tolist()}}})
            print(split, identifier, 'points', len(points), 'boxes', len(boxes), flush=True)
        (args.output_dir / (split + '_manifest.json')).write_text(json.dumps({'schema_version': 1, 'samples': entries}, indent=2) + '\n')


if __name__ == '__main__':
    main()
