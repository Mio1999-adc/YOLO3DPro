"""Volume-weighted box partitions and conservative surface-evidence states."""
from __future__ import annotations

from itertools import product
import numpy as np


def decompose_box(prism, volume, *, mode='linear', divisions=4):
    """Partition a verified rectangular prism along its longest axis or plane.

    This representation does not support holes, openings or arbitrary shapes.
    ``volume`` must be a validated closed-mesh volume in matching units.
    """
    if mode not in ('linear', 'planar') or not isinstance(divisions, int) or divisions < 1:
        raise ValueError('mode must be linear or planar and divisions must be positive')
    dims = np.asarray(prism['dimensions'], dtype=float)
    rotation = np.asarray(prism['rotation'], dtype=float)
    center = np.asarray(prism['center'], dtype=float)
    if (dims.shape != (3,) or center.shape != (3,) or rotation.shape != (3, 3)
            or not np.isfinite(dims).all() or not np.isfinite(center).all() or not np.isfinite(rotation).all()
            or np.any(dims <= 0) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
        raise ValueError('invalid reference prism')
    if volume is None or not np.isfinite(volume) or volume <= 0 or abs(volume / np.prod(dims) - 1) > .02:
        raise ValueError('reference mesh is not a validated rectangular prism')
    axes = np.argsort(dims)[::-1][:1 if mode == 'linear' else 2]
    regions = []
    for indexes in product(range(divisions), repeat=len(axes)):
        lower, upper = -dims / 2, dims / 2
        for axis, index in zip(axes, indexes):
            lower[axis] = -dims[axis] / 2 + dims[axis] * index / divisions
            upper[axis] = -dims[axis] / 2 + dims[axis] * (index + 1) / divisions
        regions.append({'region_id': '-'.join(map(str, indexes)), 'local_min': lower.tolist(),
                        'local_max': upper.tolist(), 'reference_volume': float(volume / (divisions ** len(axes))),
                        'state': 'UNKNOWN', 'surface_point_count': 0})
    return {'mode': mode, 'center': center.tolist(), 'rotation': rotation.tolist(),
            'regions': regions, 'frame': prism['frame'], 'unit': prism['unit']}


def surface_evidence(decomposition, points, *, min_points=3):
    """Record surface support without inferring solid occupancy or absence."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or min_points < 1:
        raise ValueError('points must be finite [N, 3] and min_points positive')
    local = (np.unique(points, axis=0) - np.asarray(decomposition['center'])) @ np.asarray(decomposition['rotation'])
    regions = decomposition['regions']
    # Half-open cell boundaries give each point at most one region.
    overall_max = np.max([r['local_max'] for r in regions], axis=0)
    overall_min = np.min([r['local_min'] for r in regions], axis=0)
    for region in regions:
        low, high = np.asarray(region['local_min']), np.asarray(region['local_max'])
        inside = ((local >= low) | ((np.abs(low - overall_min) < 1e-9) & (local >= low - 1e-9)))
        inside &= (local < high) | ((np.abs(high - overall_max) < 1e-9) & (local <= high + 1e-9))
        count = int(np.count_nonzero(np.all(inside, axis=1)))
        region['surface_point_count'] = count
        region['surface_support'] = count >= min_points
        region['state'] = 'UNKNOWN'
    return decomposition
