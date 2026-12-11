#!/usr/bin/env python3
"""Train the existing progress model on controlled, building-disjoint scenes."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.progress.data import collate, components_from_aligned
from yolo_pro3d.progress.model import ProgressModel, progress_loss


def load_records(root, names, labels):
    records = []
    for name in names:
        label = labels[name]
        for item in components_from_aligned(root / name):
            if item['scene_id'] != label['scene_id'] or item['component_id'] not in label['components']:
                raise ValueError(f'{name}: component or building supervision mismatch')
            target = label['components'][item['component_id']]
            value, volume = float(target['completion']), float(target['volume'])
            if not np.isfinite(value) or not 0 <= value <= 1 or not np.isfinite(volume) or volume <= 0:
                raise ValueError(f'{name}: invalid completion or volume')
            records.append((item, value, volume))
    return records


def evaluate(model, records, device, batch_size):
    errors, outputs, buildings = [], [], {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            group = records[start:start + batch_size]
            batch = {k: v.to(device) for k, v in collate([r[0] for r in group]).items()}
            result = model(batch)
            for (item, label, volume), prediction, valid in zip(group, result['prediction'], result['valid']):
                value = float(prediction) if bool(valid) else None
                outputs.append({'sample': item['sample_id'], 'component': item['component_id'],
                                'target': label, 'prediction': value, 'volume': volume})
                buildings.setdefault(item['sample_id'], []).append((value, label, volume))
                if value is not None:
                    errors.append(value - label)
    building_errors = []
    for values in buildings.values():
        if all(value is not None for value, _, _ in values):
            denominator = sum(volume for _, _, volume in values)
            building_errors.append(sum((value - label) * volume for value, label, volume in values) / denominator)
    def metrics(values):
        return {'mae': float(np.mean(np.abs(values))) if values else None,
                'rmse': float(np.sqrt(np.mean(np.square(values)))) if values else None,
                'valid': len(values)}
    return {'component': {**metrics(errors), 'total': len(records), 'coverage': len(errors) / len(records)},
            'building': {**metrics(building_errors), 'total': len(buildings),
                         'coverage': len(building_errors) / len(buildings)}, 'predictions': outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=.0001)
    parser.add_argument('--gradient-clip', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--initialize', type=Path, help='initialize weights from a compatible progress checkpoint')
    parser.add_argument('--resume', type=Path, help='resume a building-training checkpoint')
    args = parser.parse_args()
    if args.output_dir.exists() or min(args.epochs, args.batch_size) < 1 or args.learning_rate <= 0 or args.gradient_clip <= 0 or (args.initialize and args.resume):
        parser.error('output must be new; training parameters must be positive; choose initialize or resume')
    splits = json.loads((args.dataset / 'splits.json').read_text())
    labels = json.loads((args.dataset / 'supervision.json').read_text())
    digest = hashlib.sha256()
    for path in [args.dataset / 'splits.json', args.dataset / 'supervision.json'] + [
            args.dataset / (name + suffix) for group in splits.values() for name in group for suffix in ('.json', '.npz')]:
        digest.update(path.name.encode('utf-8'))
        digest.update(path.read_bytes())
    dataset_fingerprint = digest.hexdigest()
    scene_sets = [{labels[name]['scene_id'] for name in splits[key]} for key in ('train', 'validation', 'test')]
    if any(scene_sets[i] & scene_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('building leakage across dataset splits')
    records = {key: load_records(args.dataset, splits[key], labels) for key in ('train', 'validation', 'test')}
    if any(not value for value in records.values()):
        raise ValueError('all dataset partitions must contain components')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = ProgressModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=.5)
    start_epoch, best = 0, float('inf')
    if args.initialize or args.resume:
        checkpoint = torch.load(args.initialize or args.resume, map_location=device, weights_only=False)
        if checkpoint['model_config'] != {'embedding_dim': model.embedding_dim, 'object_feature_dim': 0}:
            raise ValueError('checkpoint model configuration differs')
        model.load_state_dict(checkpoint['model'])
        if args.resume:
            if checkpoint.get('dataset_fingerprint') != dataset_fingerprint or 'scheduler' not in checkpoint:
                raise ValueError('resume requires a building checkpoint with identical dataset content')
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            np.random.set_state(checkpoint['numpy_random_state'])
            torch.set_rng_state(checkpoint['torch_random_state'].cpu())
            start_epoch, best = checkpoint['epoch'] + 1, checkpoint['validation_mae']
    args.output_dir.mkdir(parents=True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    history = []
    best_path = args.output_dir / 'best.pt'
    if args.resume:
        torch.save(checkpoint, best_path)
    for epoch in range(start_epoch, start_epoch + args.epochs):
        started = time.perf_counter()
        model.train()
        order = np.random.permutation(len(records['train']))
        losses = []
        for start in range(0, len(order), args.batch_size):
            group = [records['train'][i] for i in order[start:start + args.batch_size]]
            batch = {k: v.to(device) for k, v in collate([r[0] for r in group]).items()}
            targets = torch.tensor([r[1] for r in group], device=device)
            result = model(batch)
            loss = progress_loss(result['prediction'], targets, torch.ones_like(targets, dtype=torch.bool), result['valid'])
            if loss is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate(model, records['validation'], device, args.batch_size)
        val_mae = validation['component']['mae']
        if val_mae is None or not losses:
            raise ValueError('training or validation has no valid observed components')
        log = {'epoch': epoch, 'training_loss': float(np.mean(losses)), 'validation': {k: v for k, v in validation.items() if k != 'predictions'},
               'learning_rate': optimizer.param_groups[0]['lr'], 'seconds': time.perf_counter() - started,
               'peak_gpu_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
        history.append(log)
        print(json.dumps(log), flush=True)
        scheduler.step()
        if val_mae < best:
            best = val_mae
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                        'epoch': epoch, 'validation_mae': best, 'splits': splits,
                        'dataset_fingerprint': dataset_fingerprint,
                        'model_config': {'embedding_dim': model.embedding_dim, 'object_feature_dim': 0},
                        'numpy_random_state': np.random.get_state(), 'torch_random_state': torch.get_rng_state()}, best_path)
        (args.output_dir / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    report = {key: evaluate(model, records[key], device, args.batch_size) for key in ('train', 'validation', 'test')}
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'best_epoch': checkpoint['epoch'], 'test': {k: v for k, v in report['test'].items() if k != 'predictions'}}))


if __name__ == '__main__':
    main()
