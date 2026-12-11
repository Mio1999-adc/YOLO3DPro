#!/usr/bin/env python3
"""Evaluate a fixed-assumption controlled SD-DPM building pilot."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.aligned_scene import read_aligned_scene
from yolo_pro3d.sddpm.matching import ReferenceCache, estimate_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test'), default='test')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    names = json.loads((args.dataset / 'splits.json').read_text())[args.split]
    cache, predictions = ReferenceCache(), []
    for name in names:
        meta, _ = read_aligned_scene(args.dataset / name)
        assumptions = {}
        for component in meta['references']:
            if component['semantic_class'] not in ('column', 'beam', 'wall', 'slab'):
                continue
            axis = [0, 0, 1] if component['semantic_class'] in ('column', 'wall') else [1, 0, 0]
            assumptions[component['id']] = {'axis': axis, 'frontier_visible': True, 'position_tolerance': .05}
        start = time.perf_counter()
        result, _ = estimate_scene(args.dataset / name, 'CONTROLLED_ORACLE', cache=cache,
                                   construction_assumptions=assumptions)
        predictions.append({'name': name, 'elapsed_seconds': time.perf_counter() - start, 'result': result})
    # Supervision is accessed only after every estimate has been computed.
    labels = json.loads((args.dataset / 'supervision.json').read_text())
    component_errors, global_errors, bound_hits, widths = [], [], [], []
    table = []
    for prediction in predictions:
        result, truth = prediction['result'], labels[prediction['name']]
        for component in result['components']:
            actual = truth['components'][component['component_id']]['completion']
            if component['estimated_completion'] is not None:
                component_errors.append(abs(component['estimated_completion'] - actual))
            lower, upper = component['completion_bounds']
            bound_hits.append(lower <= actual <= upper)
            widths.append(upper - lower)
        value = result['global']['completion']
        if value is not None:
            global_errors.append(abs(value - truth['completion']))
        table.append({'sample': prediction['name'], 'true_completion': truth['completion'], 'estimate': value,
                      'lower': result['global']['lower_bound'], 'upper': result['global']['upper_bound'],
                      'status': result['global']['status'], 'runtime_seconds': prediction['elapsed_seconds']})
    report = {'protocol': 'controlled oracle alignment and assumed observed frontier',
              'component_mae': float(np.mean(component_errors)) if component_errors else None,
              'component_predictions': len(component_errors), 'component_total': len(bound_hits),
              'bound_coverage': float(np.mean(bound_hits)), 'mean_bound_width': float(np.mean(widths)),
              'global_mae': float(np.mean(global_errors)) if global_errors else None,
              'global_predictions': len(global_errors), 'samples': table,
              'predeclared_component_mae_tolerance': .05, 'predeclared_global_mae_tolerance': .05}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'samples'}))


if __name__ == '__main__':
    main()
