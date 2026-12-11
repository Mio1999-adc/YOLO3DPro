"""Convert existing branch outputs without promoting unverified estimates."""
from __future__ import annotations

from .policy import BranchEstimate


def learned_estimate(record):
    provenance = record['alignment_provenance']
    if provenance not in ('oracle_assisted_controlled_alignment', 'autonomous_alignment'):
        raise ValueError('unsupported learned alignment provenance')
    mode = 'CONTROLLED_ORACLE' if provenance == 'oracle_assisted_controlled_alignment' else 'AUTONOMOUS_ESTIMATED'
    return BranchEstimate(sample_id=record['sample_id'], component_id=record['cad_component_id'],
                          value=record['progress'], valid=record['valid'], alignment_mode=mode,
                          alignment_status=record['alignment_status'], frame=record['coordinate_frame'],
                          unit=record['unit'], reliability=min(1.0, max(0, record.get('point_count', 0)) / 100),
                          provenance=record['alignment_provenance'],
                          input_fingerprint=record['input_fingerprint'])


def analytical_estimate(scene, component):
    # Assumption-based and interval-only outputs are not validated predictions.
    valid = component['validity_status'] == 'VALID_ESTIMATE' and component['estimated_completion'] is not None
    provenance = ('oracle_assisted_controlled_alignment' if scene['alignment_mode'] == 'CONTROLLED_ORACLE'
                  else 'autonomous_alignment')
    bounds = component.get('completion_bounds')
    confidence = component.get('matching_confidence')
    reliability = None if confidence is None or bounds is None else confidence * (1 - (bounds[1] - bounds[0]))
    return BranchEstimate(sample_id=scene['sample_id'], component_id=component['component_id'],
                          value=component['estimated_completion'], valid=valid,
                          alignment_mode=scene['alignment_mode'], alignment_status=scene['alignment_status'],
                          frame=scene['observation_frame'], unit=scene['unit'], reliability=reliability,
                          bounds=None if bounds is None else tuple(bounds), provenance=provenance,
                          input_fingerprint=scene['input_fingerprint'])
