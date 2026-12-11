#!/usr/bin/env python3
"""Compute conservative surface coverage from a Phase 4 aligned scene."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import yaml
from yolo_pro3d.sddpm.descriptors import DescriptorConfig
from yolo_pro3d.sddpm.matching import MatchingConfig, estimate_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aligned-scene', type=Path, required=True)
    parser.add_argument('--mode', choices=('CONTROLLED_ORACLE', 'AUTONOMOUS_ESTIMATED'), required=True)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'configs/sddpm.yaml')
    parser.add_argument('--construction-assumptions', type=Path, help='JSON component growth and visibility assumptions')
    parser.add_argument('--output', type=Path, required=True, help='output path without extension')
    args = parser.parse_args()
    options = yaml.safe_load(args.config.read_text())
    options['descriptor'] = DescriptorConfig(**options.get('descriptor', {}))
    assumptions = None if args.construction_assumptions is None else json.loads(args.construction_assumptions.read_text())
    result, arrays = estimate_scene(args.aligned_scene, args.mode, MatchingConfig(**options), construction_assumptions=assumptions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(args.output.with_suffix('.npz'), **arrays)
    print(result['sample_id'], result['status'])


if __name__ == '__main__':
    main()
