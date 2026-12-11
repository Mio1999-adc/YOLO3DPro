#!/usr/bin/env python3
"""Train the geometry-only progress branch on scene-disjoint controlled samples."""
import argparse
import json
import platform
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from yolo_pro3d.progress.data import collate, components_from_aligned
from yolo_pro3d.progress.model import ProgressModel, progress_loss


def load_split(root, names, labels):
    records = []
    for name in names:
        for component in components_from_aligned(root / name):
            label = labels[name]
            if component['component_id'] != label['component_id'] or label['basis'] != 'constructed_volume_fraction':
                raise ValueError(f'{name}: supervision does not match component or progress basis')
            records.append((component, float(label['progress'])))
    return records


def evaluate(model, records, device):
    actual, predicted, all_predictions = [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(records), 32):
            group = records[start:start + 32]
            batch = {key: value.to(device) for key, value in collate([x[0] for x in group]).items()}
            result = model(batch)
            for (_, target), prediction, valid in zip(group, result['prediction'].cpu(), result['valid'].cpu()):
                all_predictions.append({'target': target, 'prediction': float(prediction), 'valid': bool(valid)})
                if valid:
                    actual.append(target)
                    predicted.append(float(prediction))
    if not actual:
        raise ValueError('evaluation split contains no valid observations')
    errors = np.asarray(predicted) - np.asarray(actual)
    return {'mae': float(np.mean(np.abs(errors))), 'rmse': float(np.sqrt(np.mean(errors ** 2))),
            'median_absolute_error': float(np.median(np.abs(errors))), 'p90_absolute_error': float(np.percentile(np.abs(errors), 90)),
            'mean_signed_error': float(np.mean(errors)), 'evaluated': len(actual), 'total': len(records),
            'valid_rate': len(actual) / len(records), 'predictions': all_predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() or args.steps < 1 or args.batch_size < 1:
        parser.error('output must not exist and steps and batch size must be positive')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    splits = json.loads((args.dataset / 'splits.json').read_text())
    labels = json.loads((args.dataset / 'supervision.json').read_text())
    scene_sets = [{labels[name]['scene_id'] for name in splits[key]} for key in ('train', 'validation', 'test')]
    if any(scene_sets[i] & scene_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('scene leakage across splits')
    train, validation, test = [load_split(args.dataset, splits[key], labels) for key in ('train', 'validation', 'test')]
    args.output_dir.mkdir(parents=True)
    device = torch.device(args.device)
    model = ProgressModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    start_step = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint['splits'] != splits or checkpoint['feature_schema'] != 'cad-relative-v1':
            raise ValueError('resume checkpoint dataset split or feature schema differs')
        if checkpoint['model_config'] != {'embedding_dim': model.embedding_dim, 'object_feature_dim': 0}:
            raise ValueError('resume model configuration differs')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        np.random.set_state(checkpoint['numpy_random_state'])
        torch.set_rng_state(checkpoint['torch_random_state'].cpu())
        start_step = checkpoint['step']
        if args.steps <= start_step:
            raise ValueError('steps must exceed the resumed checkpoint step')
    initial = evaluate(model, train, device)
    best = float('inf')
    if args.resume is not None:
        best = checkpoint['validation_mae']
        torch.save(checkpoint, args.output_dir / 'best.pt')
    logs = []
    for step in range(start_step, args.steps):
        model.train()
        indices = np.random.randint(len(train), size=args.batch_size)
        group = [train[index] for index in indices]
        batch = {key: value.to(device) for key, value in collate([x[0] for x in group]).items()}
        targets = torch.tensor([x[1] for x in group], dtype=torch.float32, device=device)
        result = model(batch)
        loss = progress_loss(result['prediction'], targets, torch.ones_like(targets, dtype=torch.bool), result['valid'])
        if loss is None:
            continue
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None):
            raise ValueError('nonfinite training gradients')
        optimizer.step()
        if (step + 1) % 20 == 0 or step == args.steps - 1:
            metric = evaluate(model, validation, device)
            logs.append({'step': step + 1, 'loss': float(loss.detach()), 'validation_mae': metric['mae']})
            if metric['mae'] < best:
                best = metric['mae']
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step + 1,
                            'model_config': {'embedding_dim': model.embedding_dim, 'object_feature_dim': 0},
                            'feature_schema': 'cad-relative-v1', 'seed': args.seed, 'splits': splits,
                            'validation_mae': best, 'python': platform.python_version(),
                            'torch': torch.__version__, 'device': str(device),
                            'numpy_random_state': np.random.get_state(), 'torch_random_state': torch.get_rng_state()}, args.output_dir / 'best.pt')
    checkpoint = torch.load(args.output_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    final_train = evaluate(model, train, device)
    test_metrics = evaluate(model, test, device)
    mean = float(np.mean([label for _, label in train]))
    test_valid = [label for sample, label in test if len(sample['observation']) and sample['alignment_valid']]
    extent_errors, count_errors = [], []
    grouped = {}
    for name, (component, target), prediction in zip(splits['test'], test, test_metrics['predictions']):
        if not prediction['valid']:
            continue
        dimensions = component['descriptors'][:3]
        observed_extent = component['descriptors'][3:6]
        reference_extent = dimensions / np.max(dimensions)
        extent = float(np.max(observed_extent) / np.max(reference_extent))
        count = min(1.0, len(component['observation']) / len(component['reference']))
        extent_errors.append(abs(extent - target))
        count_errors.append(abs(count - target))
        category = labels[name]['class']
        grouped.setdefault(category, []).append(abs(prediction['prediction'] - target))
    report = {'initial_train': initial, 'final_train': final_train, 'test': test_metrics,
              'extent_baseline_mae': float(np.mean(extent_errors)),
              'point_count_baseline_mae': float(np.mean(count_errors)),
              'class_mae': {category: float(np.mean(values)) for category, values in grouped.items()},
              'training_mean_baseline_mae': float(np.mean(np.abs(np.asarray(test_valid) - mean))),
              'scene_counts': [len(scenes) for scenes in scene_sets], 'component_counts': [len(train), len(validation), len(test)],
              'log': logs, 'checkpoint_step': checkpoint['step']}
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report['test'].items() if key != 'predictions'}))


if __name__ == '__main__':
    main()
