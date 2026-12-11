"""Shared analytical and learning branch result contract."""
from __future__ import annotations

import math


def dual_branch_result(analytical, learned_components, alpha=None):
    if alpha is not None and (not math.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError('fusion weight must be in [0, 1]')
    by_id = {}
    for item in learned_components:
        if item.get('sample_id') != analytical['sample_id']:
            raise ValueError('branch results must refer to the same sample')
        expected_provenance = ('oracle_assisted_controlled_alignment' if analytical['alignment_mode'] == 'CONTROLLED_ORACLE' else 'autonomous_alignment')
        if item.get('alignment_provenance') != expected_provenance:
            raise ValueError('branch alignment provenance differs')
        if item.get('cad_component_id') in by_id:
            raise ValueError('duplicate learned component result')
        by_id[item['cad_component_id']] = item
    numerator = denominator = 0.0
    complete = True
    for component in analytical['components']:
        volume = component['reference_volume']
        item = by_id.get(component['component_id'])
        if (item is None or not item.get('valid') or item.get('progress') is None or
                volume is None or not math.isfinite(volume) or volume <= 0):
            complete = False
            continue
        value = item['progress']
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('learned progress must be finite and in [0, 1]')
        numerator += volume * value
        denominator += volume
    learned = numerator / denominator if complete and denominator else None
    sd = analytical['global']['completion']
    disagreement = abs(learned - sd) if learned is not None and sd is not None else None
    fusion = alpha * learned + (1 - alpha) * sd if alpha is not None and disagreement is not None else None
    return {'sample_id': analytical['sample_id'], 'c_hat_ml': learned, 'c_hat_sd': sd,
            'c_hat_fixed_diagnostic': fusion, 'absolute_disagreement': disagreement,
            'alignment_mode': analytical['alignment_mode'], 'alignment_status': analytical['alignment_status'],
            'alignment_confidence': analytical['alignment_confidence'],
            'analytical_status': analytical['status'], 'learned_status': 'COMPLETE' if learned is not None else 'UNAVAILABLE',
            'global_completion_bounds': [analytical['global']['lower_bound'], analytical['global']['upper_bound']],
            'component_results': analytical['components']}
