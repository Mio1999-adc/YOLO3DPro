#!/usr/bin/env python3
"""Run both progress branches from one already-aligned geometry export."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.fusion.policy import FusionConfig
from yolo_pro3d.progress_pipeline import predict_aligned_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aligned-scene', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--mode', required=True, choices=('CONTROLLED_ORACLE', 'AUTONOMOUS_ESTIMATED'))
    parser.add_argument('--method', default='fixed', choices=('learned', 'analytical', 'fixed', 'confidence'))
    parser.add_argument('--allow-single-branch', action='store_true')
    parser.add_argument('--assumptions', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    assumptions = None if args.assumptions is None else json.loads(args.assumptions.read_text())
    result = predict_aligned_scene(args.aligned_scene, args.checkpoint, alignment_mode=args.mode,
                                   fusion_config=FusionConfig(method=args.method, allow_single_branch=args.allow_single_branch),
                                   construction_assumptions=assumptions)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result['sample_id'], result['alignment_status'], result['building']['status'])


if __name__ == '__main__':
    main()
