#!/usr/bin/env python3
"""Run a saved progress checkpoint on a Phase 4 aligned scene."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from yolo_pro3d.progress.data import collate, components_from_aligned
from yolo_pro3d.progress.model import ProgressModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aligned-scene', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = ProgressModel(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model'])
    model.eval()
    components = components_from_aligned(args.aligned_scene)
    batch = collate(components, model.object_feature_dim)
    with torch.no_grad():
        result = model(batch)
    output = []
    for i, item in enumerate(components):
        valid = bool(result['valid'][i])
        reason = None if valid else ('alignment_unreliable' if not item['alignment_valid'] else 'insufficient_observation')
        output.append({'sample_id': item['sample_id'], 'scene_id': item['scene_id'],
                       'cad_component_id': item['component_id'], 'observed_component_id': item['observed_component_id'],
                       'input_fingerprint': item['input_fingerprint'],
                       'component_class': item['component_class'], 'estimator': 'geometry_aware_learning',
                       'progress': float(result['prediction'][i]) if valid else None, 'valid': valid,
                       'status': 'VALID' if valid else 'UNAVAILABLE', 'reason': reason,
                       'alignment_status': item['alignment_status'], 'alignment_confidence': item['alignment_confidence'],
                       'alignment_provenance': item['alignment_provenance'], 'point_count': len(item['observation']),
                       'object_features_available': item['object_features'] is not None,
                       'coordinate_frame': item['observation_frame'], 'unit': item['unit'],
                       'progress_basis': 'constructed_volume_fraction', 'checkpoint': str(args.checkpoint)})
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
