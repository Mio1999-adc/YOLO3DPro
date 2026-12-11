"""Completion under an explicitly declared constant-section growth model."""
from __future__ import annotations

import numpy as np


def linear_completion(vertices, matched_points, volume, prism, assumption):
    """Estimate continuous one-direction growth when its leading edge is visible.

    ``axis`` is a unit direction in the observation frame pointing from the
    construction origin. The reference is restricted to a rectangular prism.
    Absence of a declared visible frontier produces bounds rather than a point
    prediction. Parameters express model and visibility assumptions, never a
    construction-stage or progress label.
    """
    axis = np.asarray(assumption.get('axis'), dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1, atol=1e-6):
        raise ValueError('construction axis must be a finite unit vector in the observation frame')
    if not isinstance(assumption.get('frontier_visible'), bool):
        raise ValueError('frontier_visible must be explicitly true or false')
    tolerance = float(assumption.get('position_tolerance', .02))
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('position_tolerance must be nonnegative and finite')
    dimensions = np.asarray(prism['dimensions'], dtype=float)
    rotation = np.asarray(prism['rotation'], dtype=float)
    if dimensions.shape != (3,) or rotation.shape != (3, 3) or np.any(dimensions <= 0):
        raise ValueError('invalid reference prism')
    box_volume = float(np.prod(dimensions))
    alignment = float(np.max(np.abs(rotation.T @ axis)))
    if volume is None or box_volume <= 0 or abs(volume / box_volume - 1) > .02 or alignment < .999:
        return {'estimated_completion': None, 'completion_bounds': [0.0, 1.0],
                'validity_status': 'UNSUPPORTED_GEOMETRY', 'estimation_method': 'constant_section_linear_growth'}
    vertices = np.asarray(vertices, dtype=float)
    points = np.asarray(matched_points, dtype=float)
    projections = vertices @ axis
    start, end = float(projections.min()), float(projections.max())
    length = end - start
    if length <= 0:
        raise ValueError('construction axis has zero reference extent')
    if len(points) < 5:
        return {'estimated_completion': None, 'completion_bounds': [0.0, 1.0],
                'validity_status': 'INSUFFICIENT_GEOMETRY', 'estimation_method': 'constant_section_linear_growth'}
    # High quantile limits the influence of isolated erroneous correspondences.
    frontier = float(np.quantile(points @ axis, .99))
    estimate = float(np.clip((frontier - start) / length, 0, 1))
    lower = float(np.clip((frontier - start - tolerance) / length, 0, 1))
    if not assumption['frontier_visible']:
        return {'estimated_completion': None, 'completion_bounds': [0.0, 1.0], 'conditional_completion_bounds': [lower, 1.0],
                'validity_status': 'PARTIAL_EVIDENCE', 'estimation_method': 'constant_section_linear_growth'}
    upper = float(np.clip((frontier - start + tolerance) / length, 0, 1))
    return {'estimated_completion': estimate, 'completion_bounds': [0.0, 1.0], 'conditional_completion_bounds': [lower, upper],
            'validity_status': 'ASSUMPTION_BASED_ESTIMATE', 'estimation_method': 'constant_section_linear_growth'}
