#!/usr/bin/env python3
"""One controlled-component training step using a separately cloned official PTv3."""
import argparse
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.aligned_scene import read_aligned_scene
from yolo_pro3d.baselines.ptv3_pair import PairedProgressRegressor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-source', required=True, type=Path)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--sample', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    splits = json.loads((args.dataset / 'splits.json').read_text())
    if args.sample not in splits['train']:
        parser.error('smoke training sample must belong to the training split')
    source = args.official_source.resolve()
    package = types.ModuleType('official_ptv3')
    package.__path__ = [str(source)]
    sys.modules[package.__name__] = package
    backbone = importlib.import_module('official_ptv3.model').PointTransformerV3
    meta, arrays = read_aligned_scene(args.dataset / args.sample)
    if meta['provenance'] != 'oracle_assisted_controlled_alignment' or not meta['matches']:
        raise ValueError('smoke training requires an authorized controlled component pair')
    match = meta['matches'][0]
    ref = next(x for x in meta['references'] if x['id'] == match['cad_component_id'])
    obs = next(x for x in meta['observations'] if x['id'] == match['observation_id'])
    observed = arrays[obs['array_prefix'] + '_points']
    inverse = np.asarray(meta['observation_to_cad'])
    observed = observed @ inverse[:3, :3].T + inverse[:3, 3]
    planned = arrays[ref['array_prefix'] + '_surface_points']
    label = json.loads((args.dataset / 'supervision.json').read_text())[args.sample]['components'][ref['id']]['completion']
    torch.manual_seed(42)
    model = PairedProgressRegressor(backbone).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    prediction = model(torch.as_tensor(observed, dtype=torch.float32, device='cuda'),
                       torch.as_tensor(planned, dtype=torch.float32, device='cuda'))
    loss = torch.nn.functional.smooth_l1_loss(prediction, prediction.new_tensor(label))
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError('nonfinite loss or gradient')
    optimizer.step()
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'sample': args.sample,
                'component': ref['id'], 'protocol': 'controlled_component', 'loss': float(loss.detach()),
                'upstream_commit': '13dfa65', 'seed': 42}, args.output)
    print(json.dumps({'sample': args.sample, 'component': ref['id'], 'loss': float(loss.detach()),
                      'prediction': float(prediction.detach()), 'checkpoint': str(args.output)}))


if __name__ == '__main__':
    main()
