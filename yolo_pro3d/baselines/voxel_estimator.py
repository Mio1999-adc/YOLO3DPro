"""Registration-independent surface-voxel coverage baseline."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from yolo_pro3d.baselines.obb_icp import voxel_surface_coverage


def component_coverage(references, observed_in_reference, volumes, *, voxel_size=.1,
                       assignment_distance=.15, ambiguity_margin=.02):
    """Assign points by nearest reference sample and compute unique-voxel coverage.

    Unknown components retain their reference-volume weight. Coverage is a
    sampling-dependent surface proxy, not a constructed-volume measurement.
    """
    observed = np.asarray(observed_in_reference, dtype=float)
    if observed.ndim != 2 or observed.shape[1] != 3 or not np.isfinite(observed).all():
        raise ValueError('observations must be finite [N, 3] coordinates')
    if not references or set(references) != set(volumes):
        raise ValueError('each reference must have exactly one volume entry')
    if assignment_distance <= 0 or ambiguity_margin < 0 or not np.isfinite([assignment_distance, ambiguity_margin]).all():
        raise ValueError('invalid association thresholds')
    observed = np.unique(observed, axis=0)
    ids = list(references)
    arrays, trees = [], []
    for identifier in ids:
        points = np.asarray(references[identifier], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError(f'{identifier}: invalid reference points')
        arrays.append(points)
        trees.append(cKDTree(points))
        if volumes[identifier] is not None and (not np.isfinite(volumes[identifier]) or volumes[identifier] <= 0):
            raise ValueError(f'{identifier}: invalid reference volume')
    if len(observed):
        distances = np.column_stack([tree.query(observed)[0] for tree in trees])
        order = np.argsort(distances, axis=1, kind='stable')
        nearest = distances[np.arange(len(observed)), order[:, 0]]
        ambiguous = (distances[np.arange(len(observed)), order[:, 1]] - nearest <= ambiguity_margin) if len(ids) > 1 else np.zeros(len(observed), dtype=bool)
        valid = (nearest <= assignment_distance) & ~ambiguous
        assignments = np.where(valid, order[:, 0], -1)
    else:
        ambiguous = np.zeros(0, dtype=bool)
        assignments = np.empty(0, dtype=int)
    records = []
    for index, identifier in enumerate(ids):
        component_points = observed[assignments == index]
        coverage = voxel_surface_coverage(arrays[index], component_points, voxel_size)
        records.append({'component_id': identifier, 'reference_volume': volumes[identifier],
                        'coverage_proxy': coverage['coverage'], 'valid': coverage['coverage'] is not None,
                        'reference_voxels': coverage['reference_voxels'], 'matched_voxels': coverage['matched_voxels'],
                        'assigned_points': len(component_points)})
    known = [item for item in records if item['reference_volume'] is not None and item['valid']]
    all_volume_valid = all(item['reference_volume'] is not None for item in records)
    total = sum(item['reference_volume'] for item in records) if all_volume_valid else None
    known_volume = sum(item['reference_volume'] for item in known)
    known_proxy = sum(item['reference_volume'] * item['coverage_proxy'] for item in known) / known_volume if known_volume else None
    return {'components': records, 'building_coverage_proxy': known_proxy if len(known) == len(records) else None,
            'known_component_weighted_proxy': known_proxy,
            'known_volume_fraction': known_volume / total if total else None,
            'unknown_components': [item['component_id'] for item in records if not item['valid']],
            'unmatched_points': int(np.count_nonzero(assignments < 0)), 'ambiguous_points': int(ambiguous.sum()),
            'basis': 'reference_surface_voxel_coverage', 'assignments': assignments}
