#!/usr/bin/env python3
"""Validate procedural building files, splits and volume-based supervision."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.aligned_scene import read_aligned_scene
from yolo_pro3d.sddpm.matching import validated_volume
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit, RigidTransform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    splits = json.loads((args.dataset / 'splits.json').read_text())
    labels = json.loads((args.dataset / 'supervision.json').read_text())
    errors, scene_splits, seen_names = [], {}, set()
    component_count = 0
    for split, samples in splits.items():
        for name in samples:
            if name in seen_names:
                errors.append(f'{name}: duplicated sample in splits')
            seen_names.add(name)
            try:
                label = labels[name]
                meta, arrays = read_aligned_scene(args.dataset / name)
                scene = label['scene_id']
                if scene in scene_splits and scene_splits[scene] != split:
                    errors.append(f'{scene}: building appears in multiple splits')
                scene_splits[scene] = split
                if meta['scene_id'] != scene or meta['sample_id'] != name or meta['unit'] != 'm':
                    errors.append(f'{name}: scene, sample or unit mismatch')
                source = CoordinateFrame(meta['cad_frame'], CoordinateUnit.METRE)
                target = CoordinateFrame(meta['observation_frame'], CoordinateUnit.METRE)
                transform = RigidTransform(source, target, meta['cad_to_observation'])
                if not np.allclose(transform.inverse().matrix, meta['observation_to_cad']):
                    errors.append(f'{name}: inconsistent inverse transform')
                reference_ids = [item['id'] for item in meta['references']]
                if len(reference_ids) != len(set(reference_ids)) or set(reference_ids) != set(label['components']):
                    errors.append(f'{name}: duplicate or mismatched component IDs')
                numerator = denominator = 0.0
                for item in meta['references']:
                    component_count += 1
                    key = item['array_prefix']
                    volume = validated_volume(arrays[key + '_vertices'], arrays[key + '_faces'])
                    supervision = label['components'][item['id']]
                    value = float(supervision['completion'])
                    if volume is None or not np.isclose(volume, supervision['volume'], rtol=1e-6) or not 0 <= value <= 1:
                        errors.append(f'{name}: invalid volume or completion for {item["id"]}')
                        continue
                    numerator += volume * value
                    denominator += volume
                if denominator and not np.isclose(numerator / denominator, label['completion'], atol=1e-8):
                    errors.append(f'{name}: inconsistent volume-weighted label')
                for observation in meta['observations']:
                    points = arrays[observation['array_prefix'] + '_points']
                    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                        errors.append(f'{name}: invalid observation points')
            except (OSError, KeyError, ValueError, TypeError) as exc:
                errors.append(f'{name}: {exc}')
    if set(labels) != seen_names:
        errors.append('supervision entries do not match the split manifest')
    digest = hashlib.sha256((args.dataset / 'splits.json').read_bytes()).hexdigest()
    report = {'samples': len(seen_names), 'buildings': len(scene_splits), 'component_records': component_count,
              'split_counts': {key: len(value) for key, value in splits.items()}, 'splits_sha256': digest,
              'errors': errors, 'valid': not errors}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    return 0 if not errors else 1


if __name__ == '__main__':
    sys.exit(main())
