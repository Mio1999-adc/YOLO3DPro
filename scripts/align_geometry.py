#!/usr/bin/env python3
"""Align Phase 3 exported object geometry to a prepared CAD scene."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from yolo_pro3d.aligned_scene import controlled_alignment, write_aligned_scene
from yolo_pro3d.manifest import read_manifest
from yolo_pro3d.pipeline import prepare_sample
from yolo_pro3d.registration import AlignmentInput, ObservedComponent, RegistrationConfig, align
from yolo_pro3d.schema import RigidTransform


def load_observations(path, sample, mode):
    payload = json.loads(path.with_suffix('.json').read_text())
    frame = sample.cloud.coordinates.model
    if payload['sample_id'] != sample.original.sample_id or payload['frame'] != frame.name or payload['unit'] != frame.unit.value:
        raise ValueError('export sample ID or coordinate frame does not match manifest')
    if mode == 'controlled_geometry' and payload.get('mode') != 'controlled_oracle_ground_truth':
        raise ValueError('controlled mode requires controlled geometry exports')
    if mode == 'learned_perception' and payload.get('mode') == 'controlled_oracle_ground_truth':
        raise ValueError('learned mode cannot consume controlled geometry exports')
    result = []
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as arrays:
        for item in payload['objects']:
            if mode == 'controlled_geometry':
                identifier = str(item['oracle_instance_id'])
                points = arrays['points_' + identifier]
                indices = arrays['original_indices_' + identifier]
                confidence, box, features = 1.0, None, None
            else:
                identifier = str(item['instance_id'])
                prefix = 'instance_' + identifier
                points, indices = arrays[prefix + '_points'], arrays[prefix + '_indices']
                features = arrays[prefix + '_features']
                confidence = item['segmentation_confidence']
                box = item.get('predicted_box')
            # IDs and semantic labels in controlled exports can encode oracle identity.
            # Neither is used to infer CAD correspondence.
            result.append(ObservedComponent(identifier, points, frame, confidence=confidence,
                                            point_indices=indices, detection_box=box, pooled_features=features))
    return tuple(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--perception-output-dir', type=Path, required=True)
    parser.add_argument('--input-mode', choices=('controlled_geometry', 'learned_perception'), required=True)
    parser.add_argument('--initial-transform', type=Path, help='JSON 4x4 CAD-to-observation matrix')
    parser.add_argument('--controlled-transform', type=Path, help='oracle CAD-to-observation JSON matrix')
    parser.add_argument('--controlled-correspondences', type=Path, help='oracle observation-to-CAD ID JSON mapping')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--distance-threshold', type=float, default=.15)
    args = parser.parse_args()
    controlled = args.controlled_transform is not None or args.controlled_correspondences is not None
    if controlled and (args.input_mode != 'controlled_geometry' or not args.controlled_transform or not args.controlled_correspondences or args.initial_transform):
        parser.error('controlled alignment requires controlled geometry, both oracle files, and no initial transform')
    if args.output_dir.exists():
        parser.error('output directory already exists')
    samples = read_manifest(args.manifest, args.dataset_root)
    args.output_dir.mkdir(parents=True)
    for index, original in enumerate(samples):
        prepared = prepare_sample(original)
        observations = load_observations(args.perception_output_dir / f'sample_{index:04d}', prepared, args.input_mode)
        initial = None
        if args.initial_transform:
            matrix = np.asarray(json.loads(args.initial_transform.read_text()), dtype=float)
            initial = RigidTransform(prepared.cad.working_frame, prepared.cloud.coordinates.model, matrix)
        data = AlignmentInput(original.sample_id, prepared.alignment.components, observations,
                              prepared.cloud.coordinates.model, args.input_mode, initial,
                              'user' if initial is not None else None)
        if controlled:
            matrix = np.asarray(json.loads(args.controlled_transform.read_text()), dtype=float)
            transform = RigidTransform(prepared.cad.working_frame, prepared.cloud.coordinates.model, matrix)
            pairs = json.loads(args.controlled_correspondences.read_text())
            result = controlled_alignment(data, transform, pairs, args.distance_threshold)
        else:
            result = align(data, RegistrationConfig(distance_threshold=args.distance_threshold))
        result.update({'sample_id': original.sample_id, 'mode': args.input_mode,
                       'cad_frame': prepared.cad.working_frame.name,
                       'observation_frame': prepared.cloud.coordinates.model.name, 'unit': 'm'})
        write_aligned_scene(args.output_dir / f'sample_{index:04d}', data, result)
        print(original.sample_id, result['status'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
