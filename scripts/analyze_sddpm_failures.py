#!/usr/bin/env python3
"""Reproduce the original conditional protocol and evaluate its failure categories."""
import argparse
import collections
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.aligned_scene import read_aligned_scene
from yolo_pro3d.sddpm.matching import ReferenceCache, estimate_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--split', default='test', choices=('train', 'validation', 'test'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    names = json.loads((args.dataset / 'splits.json').read_text())[args.split]
    cache, predicted = ReferenceCache(), []
    for name in names:
        meta, _ = read_aligned_scene(args.dataset / name)
        assumptions = {item['id']: {'axis': [0, 0, 1] if item['semantic_class'] in ('column', 'wall') else [1, 0, 0],
                                    'frontier_visible': True, 'position_tolerance': .05}
                       for item in meta['references']}
        result, _ = estimate_scene(args.dataset / name, 'CONTROLLED_ORACLE', cache=cache,
                                   construction_assumptions=assumptions)
        predicted.append((name, result))
    labels = json.loads((args.dataset / 'supervision.json').read_text())
    statuses, reasons = collections.Counter(), collections.Counter()
    no_estimate_actual, violations, component_errors, global_errors, rows = [], [], [], [], []
    for name, result in predicted:
        truth = labels[name]
        for component in result['components']:
            actual = truth['components'][component['component_id']]['completion']
            status = component['validity_status']
            statuses[status] += 1
            estimate = component['estimated_completion']
            if estimate is None:
                no_estimate_actual.append(actual)
                if component['matched_point_count'] == 0:
                    reasons['no_matched_points'] += 1
                else:
                    reasons[status] += 1
            else:
                component_errors.append(abs(estimate - actual))
            lower, upper = component.get('conditional_completion_bounds', component['completion_bounds'])
            if actual < lower or actual > upper:
                violation = 'below_lower' if actual < lower else 'above_upper'
                violations.append({'sample': name, 'component': component['component_id'], 'truth': actual,
                                   'bounds': [lower, upper], 'reason': violation})
                reasons['interval_' + violation] += 1
        overall = result['global']['completion']
        if overall is not None:
            global_errors.append(abs(overall - truth['completion']))
        rows.append({'sample': name, 'true_completion': truth['completion'], 'global_estimate': overall,
                     'unknown_volume_fraction': result['global']['unknown_volume_fraction'],
                     'component_count': len(result['components'])})
    report = {'status_counts': dict(statuses), 'failure_categories': dict(reasons),
              'unestimated_zero_truth': sum(np.isclose(no_estimate_actual, 0)),
              'unestimated_nonzero_truth': sum(np.asarray(no_estimate_actual) > 1e-9),
              'component_mae': float(np.mean(component_errors)) if component_errors else None,
              'global_mae': float(np.mean(global_errors)) if global_errors else None,
              'conditional_interval_violations': violations, 'samples': rows}
    # Cast NumPy counts to ordinary ints for JSON portability.
    report['unestimated_zero_truth'] = int(report['unestimated_zero_truth'])
    report['unestimated_nonzero_truth'] = int(report['unestimated_nonzero_truth'])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ('samples', 'conditional_interval_violations')}))


if __name__ == '__main__':
    main()
