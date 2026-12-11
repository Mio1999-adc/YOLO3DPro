#!/usr/bin/env python3
"""Run the conventional OBB/ICP plus component voxel-coverage baseline."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.baselines.scene_baseline import run_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aligned-scene', type=Path, required=True)
    parser.add_argument('--protocol', required=True, choices=('controlled', 'autonomous'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--voxel-size', type=float, default=.1)
    parser.add_argument('--distance-threshold', type=float, default=.3)
    parser.add_argument('--assignment-distance', type=float, default=.15)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    result = run_scene(args.aligned_scene, protocol=args.protocol, voxel_size=args.voxel_size,
                       distance_threshold=args.distance_threshold, assignment_distance=args.assignment_distance)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result['sample_id'], result['registration']['status'])


if __name__ == '__main__':
    main()
