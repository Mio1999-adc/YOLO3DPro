#!/usr/bin/env python3
"""Evaluate saved learned and SD-DPM branches on identical controlled scenes."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.aligned_scene import read_aligned_scene
from yolo_pro3d.progress.data import collate, components_from_aligned
from yolo_pro3d.progress.model import ProgressModel
from yolo_pro3d.sddpm.matching import ReferenceCache, estimate_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation', 'test'), default='test')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    split = json.loads((args.dataset / 'splits.json').read_text())[args.split]
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = ProgressModel(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model'])
    model.eval()
    cache, predictions = ReferenceCache(), []
    for name in split:
        path = args.dataset / name
        meta, _ = read_aligned_scene(path)
        items = components_from_aligned(path)
        batch = collate(items, model.object_feature_dim)
        with torch.no_grad():
            output = model(batch)
        assumptions = {item['id']: {'axis': [0, 0, 1] if item['semantic_class'] in ('column', 'wall') else [1, 0, 0],
                                    'frontier_visible': True, 'position_tolerance': .05}
                       for item in meta['references']}
        analytical, _ = estimate_scene(path, 'CONTROLLED_ORACLE', cache=cache, construction_assumptions=assumptions)
        learned = {item['component_id']: float(output['prediction'][i]) if output['valid'][i] else None
                   for i, item in enumerate(items)}
        predictions.append((name, learned, analytical))
    # Evaluator-only supervision is read after both inference paths complete.
    labels = json.loads((args.dataset / 'supervision.json').read_text())
    learned_errors, analytical_errors, disagreements = [], [], []
    learned_count, analytical_count, total = 0, 0, 0
    records = []
    for name, learned, analytical in predictions:
        truth = labels[name]
        for component in analytical['components']:
            identifier = component['component_id']
            actual = truth['components'][identifier]['completion']
            ml, sd = learned[identifier], component['estimated_completion']
            total += 1
            learned_count += ml is not None
            analytical_count += sd is not None
            if ml is not None and sd is not None:
                learned_errors.append(abs(ml - actual))
                analytical_errors.append(abs(sd - actual))
                disagreements.append(abs(ml - sd))
            records.append({'sample': name, 'component_id': identifier, 'truth': actual,
                            'learned': ml, 'analytical': sd, 'analytical_status': component['validity_status']})
    report = {'checkpoint': str(args.checkpoint), 'split': args.split, 'controlled_alignment': True,
              'analytical_frontier_assumption': True, 'progress_basis': 'summed_component_volume',
              'component_total': total, 'learned_count': int(learned_count), 'analytical_count': int(analytical_count),
              'common_count': len(learned_errors),
              'learned_common_mae': float(np.mean(learned_errors)) if learned_errors else None,
              'analytical_common_mae': float(np.mean(analytical_errors)) if analytical_errors else None,
              'mean_absolute_disagreement': float(np.mean(disagreements)) if disagreements else None,
              'components': records}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'components'}))


if __name__ == '__main__':
    main()
