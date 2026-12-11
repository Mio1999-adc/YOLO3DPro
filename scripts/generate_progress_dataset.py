#!/usr/bin/env python3
"""Generate scene-disjoint constant-cross-section synthetic progress geometry."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import trimesh
from yolo_pro3d.alignment import ComponentGeometry, prism_from_points, _sample_surface
from yolo_pro3d.aligned_scene import controlled_alignment, write_aligned_scene
from yolo_pro3d.registration import AlignmentInput, ObservedComponent
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit, RigidTransform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-scenes', type=int, default=8)
    parser.add_argument('--val-scenes', type=int, default=2)
    parser.add_argument('--test-scenes', type=int, default=2)
    parser.add_argument('--points', type=int, default=96)
    parser.add_argument('--seed', type=int, default=51)
    parser.add_argument('--occlusion-probability', type=float, default=0.1)
    parser.add_argument('--stages', type=float, nargs='+', default=[0, .1, .25, .5, .75, .9, 1])
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('output directory already exists')
    if min(args.train_scenes, args.val_scenes, args.test_scenes) < 1 or args.points < 4 or not 0 <= args.occlusion_probability <= 1 or any(not 0 <= stage <= 1 for stage in args.stages):
        parser.error('each split needs at least one scene and at least four sample points')
    args.output_dir.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    frame = CoordinateFrame('synthetic_cad', CoordinateUnit.METRE)
    observation_frame = CoordinateFrame('synthetic_observation', CoordinateUnit.METRE)
    transform = RigidTransform(frame, observation_frame, np.eye(4))
    stages = args.stages
    types = {'column': ([.6, .6, 3], 2), 'beam': ([3, .5, .6], 0),
             'wall': ([3, .3, 2.5], 2), 'slab': ([3, 2.5, .3], 0)}
    index, labels = {'train': [], 'validation': [], 'test': []}, {}
    counter = 0
    for split, scene_count in [('train', args.train_scenes), ('validation', args.val_scenes), ('test', args.test_scenes)]:
        for scene_index in range(scene_count):
            scene = f'{split}-{scene_index:03d}'
            for category, (base, axis) in types.items():
                dimensions = np.asarray(base) * rng.uniform(.8, 1.2, 3)
                reference_mesh = trimesh.creation.box(extents=dimensions)
                vertices, faces = np.asarray(reference_mesh.vertices), np.asarray(reference_mesh.faces)
                points = _sample_surface(vertices, faces, args.points, args.seed + counter)
                prism = prism_from_points(category, vertices, frame)
                ref = ComponentGeometry(category, vertices, faces, None, prism, vertices.mean(axis=0),
                                        float(reference_mesh.area), float(reference_mesh.volume), points, True, category)
                for stage in stages:
                    count = int(rng.integers(args.points // 2, args.points + 1))
                    visible = float(rng.uniform(.65, 1))
                    observed = np.empty((0, 3))
                    completely_occluded = stage > 0 and rng.random() < args.occlusion_probability
                    if stage > 0 and not completely_occluded:
                        partial_dimensions = dimensions.copy()
                        partial_dimensions[axis] *= stage
                        partial = trimesh.creation.box(extents=partial_dimensions)
                        shift = np.zeros(3)
                        shift[axis] = -(dimensions[axis] - partial_dimensions[axis]) / 2
                        partial.apply_translation(shift)
                        observed = _sample_surface(np.asarray(partial.vertices), np.asarray(partial.faces),
                                                   count, args.seed + counter + 1)
                        visible_count = max(1, int(count * visible))
                        observed = observed[:visible_count] + rng.normal(0, .002, (visible_count, 3))
                    obs = () if not len(observed) else (ObservedComponent('observation', observed, observation_frame),)
                    data = AlignmentInput(scene + '-component', (ref,), obs, observation_frame, 'controlled_geometry')
                    alignment = controlled_alignment(data, transform, {} if not obs else {'observation': category})
                    name = f'sample_{counter:06d}'
                    write_aligned_scene(args.output_dir / name, data, alignment, scene_id=scene)
                    index[split].append(name)
                    labels[name] = {'component_id': category, 'progress': stage, 'basis': 'constructed_volume_fraction',
                                    'scene_id': scene, 'class': category, 'sampling_fraction': visible,
                                    'point_count': len(observed), 'noise_std_m': .002, 'completely_occluded': completely_occluded}
                    counter += 1
    (args.output_dir / 'splits.json').write_text(json.dumps(index, indent=2) + '\n')
    (args.output_dir / 'supervision.json').write_text(json.dumps(labels, indent=2) + '\n')
    print(f'generated {counter} samples in {args.output_dir}')


if __name__ == '__main__':
    main()
