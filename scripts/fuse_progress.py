#!/usr/bin/env python3
"""Fuse saved Phase 5 and SD-DPM component results with validity checks."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.fusion.adapters import analytical_estimate, learned_estimate
from yolo_pro3d.fusion.policy import FusionConfig, fuse
from yolo_pro3d.sddpm.matching import aggregate_components


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learned', type=Path, required=True)
    parser.add_argument('--analytical', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=('learned', 'analytical', 'fixed', 'confidence'), default='fixed')
    parser.add_argument('--alpha', type=float, default=.5)
    parser.add_argument('--allow-single-branch', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    learned = json.loads(args.learned.read_text())
    analytical = json.loads(args.analytical.read_text())
    by_id = {}
    for item in learned:
        if item['cad_component_id'] in by_id:
            raise ValueError('duplicate learned component')
        by_id[item['cad_component_id']] = item
    config = FusionConfig(method=args.method, alpha=args.alpha, allow_single_branch=args.allow_single_branch)
    results, volumes = [], []
    for item in analytical['components']:
        record = by_id.get(item['component_id'])
        if record is None:
            raise ValueError('missing learned component record')
        ml = learned_estimate(record)
        sd = analytical_estimate(analytical, item)
        if not ml.input_fingerprint or len(ml.input_fingerprint) != 64:
            raise ValueError('aligned-scene fingerprint is missing or invalid')
        result = fuse(ml, sd, config)
        results.append(result)
        volumes.append({'reference_volume': item['reference_volume'],
                        'estimated_completion': result['value'] if result['valid'] else None,
                        'completion_bounds': [0., 1.]})
    output = {'sample_id': analytical['sample_id'], 'components': results, 'global': aggregate_components(volumes),
              'analytical_global_bounds': [analytical['global']['lower_bound'], analytical['global']['upper_bound']]}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(output['sample_id'], output['global']['status'])


if __name__ == '__main__':
    main()
