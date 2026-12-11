"""Run learned and analytical branches on one existing aligned-scene payload.

Perception and registration remain separate upstream steps. This interface
preserves their validity state and cannot supply ground-truth alignment.
"""
from __future__ import annotations

from pathlib import Path
import time

import torch
from .fusion.adapters import analytical_estimate, learned_estimate
from .fusion.policy import FusionConfig, fuse
from .progress.data import collate, components_from_aligned
from .progress.model import ProgressModel
from .sddpm.matching import MatchingConfig, aggregate_components, estimate_scene


def predict_aligned_scene(path, checkpoint_path, *, alignment_mode, fusion_config=FusionConfig(),
                          matching_config=MatchingConfig(), construction_assumptions=None):
    """Return component and building results for one aligned input and checkpoint."""
    started = time.perf_counter()
    checkpoint = torch.load(Path(checkpoint_path), map_location='cpu', weights_only=False)
    model = ProgressModel(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model'])
    model.eval()
    components = components_from_aligned(path)
    inputs = collate(components, model.object_feature_dim)
    with torch.no_grad():
        learned = model(inputs)
    analytical, _ = estimate_scene(path, alignment_mode, matching_config,
                                   construction_assumptions=construction_assumptions)
    indexed = {item['component_id']: (index, item) for index, item in enumerate(components)}
    outputs, aggregate = [], []
    for component in analytical['components']:
        index, item = indexed[component['component_id']]
        valid = bool(learned['valid'][index])
        record = {'sample_id': item['sample_id'], 'cad_component_id': item['component_id'],
                  'progress': float(learned['prediction'][index]) if valid else None,
                  'valid': valid, 'alignment_provenance': item['alignment_provenance'],
                  'alignment_status': item['alignment_status'], 'coordinate_frame': item['observation_frame'],
                  'unit': item['unit'], 'point_count': len(item['observation']),
                  'input_fingerprint': item['input_fingerprint']}
        ml = learned_estimate(record)
        sd = analytical_estimate(analytical, component)
        fused = fuse(ml, sd, fusion_config)
        outputs.append({'component_id': component['component_id'], 'learned': record,
                        'analytical': component, 'fused': fused})
        aggregate.append({'reference_volume': component['reference_volume'],
                          'estimated_completion': fused['value'] if fused['valid'] else None,
                          'completion_bounds': [0., 1.]})
    return {'sample_id': analytical['sample_id'], 'alignment_mode': alignment_mode,
            'alignment_status': analytical['alignment_status'], 'input_fingerprint': analytical['input_fingerprint'],
            'components': outputs, 'building': aggregate_components(aggregate),
            'analytical_global': analytical['global'], 'runtime_seconds': time.perf_counter() - started,
            'checkpoint': str(checkpoint_path), 'pipeline_scope': 'aligned_geometry_progress_only'}
