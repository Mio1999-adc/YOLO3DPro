#!/usr/bin/env python3
"""Run PCA-OBB initialization, ICP and surface voxel coverage."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from yolo_pro3d.baselines.obb_icp import register, voxel_surface_coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--points', type=Path, required=True, help='NPZ with reference and observation arrays')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--distance-threshold', type=float, default=.3)
    parser.add_argument('--voxel-size', type=float, default=.1)
    args = parser.parse_args()
    with np.load(args.points, allow_pickle=False) as archive:
        reference, observation = archive['reference'], archive['observation']
    result = register(reference, observation, distance_threshold=args.distance_threshold)
    if result['transform'] is not None:
        matrix = result['transform']
        transformed = reference @ matrix[:3, :3].T + matrix[:3, 3]
        result['coverage'] = voxel_surface_coverage(transformed, observation, args.voxel_size)
        result['transform'] = matrix.tolist()
        result['initial_transform'] = result['initial_transform'].tolist()
    result.update({'method_id': 'obb_icp_voxel', 'completion': None,
                   'coverage_basis': 'surface_voxels', 'completion_reason': 'surface coverage is not volume completion'})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result['status'])


if __name__ == '__main__':
    main()
