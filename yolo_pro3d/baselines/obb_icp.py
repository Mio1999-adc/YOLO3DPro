"""PCA-oriented box initialization with conventional trimmed point ICP."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from itertools import permutations, product
import time


def _signed_permutations():
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            matrix = np.eye(3)[:, order] * signs
            if np.linalg.det(matrix) > 0:
                yield matrix


def oriented_box(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('OBB requires nonempty finite [N, 3] points')
    center = points.mean(axis=0)
    centered = points - center
    values, vectors = np.linalg.eigh(centered.T @ centered)
    singular = np.sqrt(np.maximum(values[::-1], 0))
    axes = vectors[:, ::-1]
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    local = (points - center) @ axes
    minimum, maximum = local.min(axis=0), local.max(axis=0)
    dimensions = maximum - minimum
    box_center = center + axes @ ((minimum + maximum) / 2)
    corners = np.asarray(list(product((-0.5, .5), repeat=3))) * dimensions
    scale = max(float(singular[0]) if len(singular) else 0, 1e-12)
    rank = int(np.count_nonzero(singular > scale * 1e-6))
    return {'center': box_center, 'rotation': axes, 'dimensions': dimensions,
            'corners': corners @ axes.T + box_center, 'rank': rank,
            'orientation_ambiguous': rank < 3 or any(abs(singular[i] - singular[i + 1]) < scale * 1e-3 for i in range(len(singular) - 1))}

def _frame(points):
    center = points.mean(axis=0)
    _, _, vectors = np.linalg.svd(points - center, full_matrices=False)
    axes = vectors.T
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    return center, axes


def _kabsch(source, target):
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @ (target - target_center))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = target_center - rotation @ source_center
    return matrix


def register(reference, observation, *, distance_threshold=.3, max_iterations=30, trim_fraction=.8, min_inliers=3, tolerance=1e-7):
    started = time.perf_counter()
    reference, observation = np.asarray(reference, dtype=float), np.asarray(observation, dtype=float)
    for name, points in [('reference', reference), ('observation', observation)]:
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError(f'{name} must be a finite [N, 3] array')
    reference, observation = np.unique(reference, axis=0), np.unique(observation, axis=0)
    if len(reference) < 3 or len(observation) < 3:
        return {'status': 'INSUFFICIENT_GEOMETRY', 'transform': None, 'residual': None}
    if (distance_threshold <= 0 or not np.isfinite(distance_threshold) or max_iterations < 1
            or not 0 < trim_fraction <= 1 or min_inliers < 3 or tolerance <= 0 or not np.isfinite(tolerance)):
        raise ValueError('invalid ICP configuration')
    ref_box, obs_box = oriented_box(reference), oriented_box(observation)
    if ref_box['rank'] < 2 or obs_box['rank'] < 2:
        return {'status': 'INSUFFICIENT_GEOMETRY', 'transform': None, 'residual': None}
    ref_center, ref_axes = _frame(reference)
    obs_center, obs_axes = _frame(observation)
    tree = cKDTree(reference)
    best = None
    for permutation in _signed_permutations():
        pose = np.eye(4)
        pose[:3, :3] = obs_axes @ permutation @ ref_axes.T
        pose[:3, 3] = obs_center - pose[:3, :3] @ ref_center
        initial = pose.copy()
        history = []
        converged = False
        for _ in range(max_iterations):
            local = (observation - pose[:3, 3]) @ pose[:3, :3]
            distances, indices = tree.query(local)
            cutoff = min(distance_threshold, float(np.quantile(distances, trim_fraction)))
            keep = distances <= cutoff
            if keep.sum() < min_inliers:
                break
            history.append(float(np.mean(distances[keep])))
            updated = _kabsch(reference[indices[keep]], observation[keep])
            if np.linalg.norm(updated - pose) < tolerance:
                pose = updated
                converged = True
                break
            pose = updated
        distances = tree.query((observation - pose[:3, 3]) @ pose[:3, :3])[0]
        inliers = distances <= distance_threshold
        if inliers.sum() < min_inliers:
            continue
        residual = float(np.mean(distances[inliers]))
        score = residual + distance_threshold * (1 - inliers.mean())
        if best is None or score < best['score']:
            best = {'status': 'ESTIMATED', 'transform': pose, 'residual': residual,
                    'inlier_ratio': float(inliers.mean()), 'inlier_count': int(inliers.sum()),
                    'score': score, 'initial_transform': initial, 'iterations': len(history),
                    'residual_history': history, 'converged': converged,
                    'reference_rank': ref_box['rank'], 'observation_rank': obs_box['rank'],
                    'orientation_ambiguous': ref_box['orientation_ambiguous'] or obs_box['orientation_ambiguous']}
    if best is None:
        return {'status': 'NO_CORRESPONDENCE', 'transform': None, 'residual': None, 'runtime_seconds': time.perf_counter() - started}
    best['runtime_seconds'] = time.perf_counter() - started
    return best


def voxel_surface_coverage(reference, observation, voxel_size):
    reference, observation = np.asarray(reference, dtype=float), np.asarray(observation, dtype=float)
    if voxel_size <= 0 or not np.isfinite(voxel_size):
        raise ValueError('voxel size must be positive')
    if reference.ndim != 2 or observation.ndim != 2 or reference.shape[1:] != (3,) or observation.shape[1:] != (3,):
        raise ValueError('point arrays must have shape [N, 3]')
    if not np.isfinite(reference).all() or not np.isfinite(observation).all():
        raise ValueError('points must be finite')
    if not len(reference) or not len(observation):
        return {'coverage': None, 'reference_voxels': 0, 'matched_voxels': 0}
    ref_voxels = np.unique(np.floor(reference / voxel_size).astype(np.int64), axis=0)
    obs_voxels = {tuple(row) for row in np.floor(observation / voxel_size).astype(np.int64)}
    matched = sum(tuple(row) in obs_voxels for row in ref_voxels)
    return {'coverage': matched / len(ref_voxels), 'reference_voxels': len(ref_voxels), 'matched_voxels': matched}
