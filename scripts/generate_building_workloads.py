#!/usr/bin/env python3
"""Generate small scene-disjoint procedural structural building workloads."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import trimesh
from yolo_pro3d.alignment import ComponentGeometry, _sample_surface, prism_from_points
from yolo_pro3d.aligned_scene import controlled_alignment, write_aligned_scene
from yolo_pro3d.registration import AlignmentInput, ObservedComponent
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit, RigidTransform


def building(seed, floors):
    rng = np.random.default_rng(seed)
    width, depth, height = rng.uniform(3.8, 4.2), rng.uniform(3.0, 3.4), rng.uniform(2.8, 3.2)
    items = []
    for floor in range(floors):
        base = floor * height
        specifications = []
        for x in (-width / 2, width / 2):
            for y in (-depth / 2, depth / 2):
                specifications.append(('column', [.25, .35, height], [x, y, base + height / 2], 2))
        for y in (-depth / 2, depth / 2):
            specifications.append(('beam', [width, .3, .25], [0, y, base + height], 0))
        specifications.append(('wall', [width, .2, height], [0, 0, base + height / 2], 2))
        specifications.append(('slab', [width, depth, .2], [0, 0, base + height + .2], 0))
        for index, (category, dimensions, center, axis) in enumerate(specifications):
            mesh = trimesh.creation.box(extents=dimensions)
            mesh.apply_translation(center)
            items.append({'id': f'f{floor}_{category}_{index}', 'class': category, 'mesh': mesh, 'axis': axis,
                          'dimensions': np.array(dimensions), 'center': np.array(center)})
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--floors', type=int, default=2)
    parser.add_argument('--scenes-per-split', type=int, default=1)
    parser.add_argument('--points-per-component', type=int, default=96)
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--noise', type=float, default=.001)
    parser.add_argument('--min-points-per-component', type=int, help='lower bound for observation density')
    parser.add_argument('--occlusion-fraction', type=float, default=0.0, help='maximum random visible-surface clipping fraction')
    parser.add_argument('--pose-rotation-degrees', type=float, default=0.0, help='maximum random yaw magnitude')
    parser.add_argument('--pose-translation', type=float, default=0.0, help='maximum absolute translation in metres')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('output directory already exists')
    if args.floors < 1 or args.scenes_per_split < 1 or args.points_per_component < 8 or args.noise < 0:
        parser.error('invalid building workload parameters')
    min_points = args.min_points_per_component or args.points_per_component
    if (min_points < 8 or min_points > args.points_per_component or not 0 <= args.occlusion_fraction < 1
            or args.pose_rotation_degrees < 0 or args.pose_translation < 0):
        parser.error('invalid density, occlusion or pose parameters')
    args.output_dir.mkdir(parents=True)
    frame = CoordinateFrame('building_cad', CoordinateUnit.METRE)
    observation_frame = CoordinateFrame('building_observation', CoordinateUnit.METRE)
    splits = {key: [] for key in ('train', 'validation', 'test')}
    labels = {}
    number = 0
    for split_index, split in enumerate(splits):
        for building_index in range(args.scenes_per_split):
            scene = f'{split}-{building_index:03d}'
            seed = args.seed + split_index * 10000 + building_index * 100
            rng = np.random.default_rng(seed)
            items = building(seed, args.floors)
            reference = []
            for index, item in enumerate(items):
                mesh = item['mesh']
                vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
                reference.append(ComponentGeometry(item['id'], vertices, faces, None,
                                 prism_from_points(item['id'], vertices, frame), vertices.mean(axis=0),
                                 float(mesh.area), float(mesh.volume),
                                 _sample_surface(vertices, faces, args.points_per_component, seed + index),
                                 True, item['class']))
            volumes = np.array([item['mesh'].volume for item in items])
            for requested in (0, .1, .3, .5, .7, .9, 1):
                angle = np.deg2rad(rng.uniform(-args.pose_rotation_degrees, args.pose_rotation_degrees))
                cosine, sine = np.cos(angle), np.sin(angle)
                matrix = np.eye(4)
                matrix[:3, :3] = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
                matrix[:3, 3] = rng.uniform(-args.pose_translation, args.pose_translation, 3)
                pose = RigidTransform(frame, observation_frame, matrix)
                remaining = requested * volumes.sum()
                fractions = np.clip((remaining - np.r_[0, np.cumsum(volumes)[:-1]]) / volumes, 0, 1)
                observations, pairs = [], {}
                for index, (item, fraction) in enumerate(zip(items, fractions)):
                    if fraction <= 1e-12:
                        continue
                    dimensions = item['dimensions'].copy()
                    axis = item['axis']
                    dimensions[axis] *= fraction
                    constructed = trimesh.creation.box(extents=dimensions)
                    center = item['center'].copy()
                    center[axis] -= (item['dimensions'][axis] - dimensions[axis]) / 2
                    constructed.apply_translation(center)
                    actual = float(constructed.volume / item['mesh'].volume)
                    if not np.isclose(actual, fraction, atol=1e-8):
                        raise ValueError('constructed volume differs from calculated stage')
                    count = int(rng.integers(min_points, args.points_per_component + 1))
                    samples = _sample_surface(np.asarray(constructed.vertices), np.asarray(constructed.faces),
                                              count, seed + number * 100 + index)
                    if args.occlusion_fraction:
                        fraction_hidden = rng.uniform(0, args.occlusion_fraction)
                        direction = rng.normal(size=3)
                        projection = samples @ direction
                        samples = samples[projection >= np.quantile(projection, fraction_hidden)]
                    samples = pose.apply(samples)
                    samples += rng.normal(0, args.noise, samples.shape)
                    name = f'observation_{index}'
                    observations.append(ObservedComponent(name, samples, observation_frame))
                    pairs[name] = item['id']
                sample = f'sample_{number:05d}'
                data = AlignmentInput(sample, tuple(reference), tuple(observations), observation_frame, 'controlled_geometry')
                aligned = controlled_alignment(data, pose, pairs)
                write_aligned_scene(args.output_dir / sample, data, aligned, scene_id=scene)
                labels[sample] = {'scene_id': scene, 'requested_completion': requested,
                                  'completion': float(np.dot(fractions, volumes) / volumes.sum()),
                                  'progress_basis': 'summed_component_volume',
                                  'components': {item['id']: {'volume': float(volume), 'completion': float(fraction)}
                                                 for item, volume, fraction in zip(items, volumes, fractions)}}
                splits[split].append(sample)
                number += 1
    (args.output_dir / 'splits.json').write_text(json.dumps(splits, indent=2) + '\n')
    (args.output_dir / 'supervision.json').write_text(json.dumps(labels, indent=2) + '\n')
    print(f'generated {number} stages with {args.floors} floors in {args.output_dir}')


if __name__ == '__main__':
    main()
