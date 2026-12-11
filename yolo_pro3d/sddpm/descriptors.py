"""Local descriptors for sampled surface geometry."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class DescriptorConfig:
    radius: float = .2
    min_neighbors: int = 3
    max_neighbors: int = 32
    knn_fallback: bool = True

    def __post_init__(self):
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError('descriptor radius must be positive and finite')
        if self.min_neighbors < 1 or self.max_neighbors < self.min_neighbors:
            raise ValueError('invalid neighborhood limits')


def local_descriptors(points, config=DescriptorConfig()):
    """Return per-point density, spacing, shape and normal, with validity masks.

    Duplicate coordinates are omitted from neighborhoods. Density counts other
    unique points inside the radius. kNN fallback is used only for shape and
    spacing, not the fixed-radius density estimate.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('points must be a finite [N, 3] array')
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    size = len(unique)
    density = np.zeros(size)
    spacing = np.zeros(size)
    eigenvalues = np.zeros((size, 3))
    normals = np.zeros((size, 3))
    valid = np.zeros(size, dtype=bool)
    if size:
        tree = cKDTree(unique)
        for i, point in enumerate(unique):
            neighbors = tree.query_ball_point(point, config.radius)
            neighbors = [j for j in neighbors if j != i]
            density[i] = len(neighbors) / (4 * np.pi * config.radius ** 3 / 3)
            neighbors.sort(key=lambda j: (np.linalg.norm(unique[j] - point), j))
            if len(neighbors) < config.min_neighbors and config.knn_fallback and size > 1:
                _, indexes = tree.query(point, k=min(config.max_neighbors + 1, size))
                neighbors = [int(j) for j in np.atleast_1d(indexes) if j != i]
            neighbors = neighbors[:config.max_neighbors]
            if neighbors:
                spacing[i] = float(np.linalg.norm(unique[neighbors] - point, axis=1).mean())
            if len(neighbors) >= max(config.min_neighbors, 3):
                local = unique[neighbors] - unique[neighbors].mean(axis=0)
                values, vectors = np.linalg.eigh(local.T @ local / len(neighbors))
                eigenvalues[i] = np.maximum(values[::-1], 0)
                normals[i] = vectors[:, 0]
                valid[i] = eigenvalues[i, 0] > 1e-15
    largest = eigenvalues[:, 0]
    shape = np.zeros((size, 3))
    nonzero = largest > 1e-15
    shape[nonzero, 0] = (largest[nonzero] - eigenvalues[nonzero, 1]) / largest[nonzero]
    shape[nonzero, 1] = (eigenvalues[nonzero, 1] - eigenvalues[nonzero, 2]) / largest[nonzero]
    shape[nonzero, 2] = eigenvalues[nonzero, 2] / largest[nonzero]
    # Medians provide per-cloud sampling normalization, never supervision.
    positive_density = density[density > 0]
    positive_spacing = spacing[spacing > 0]
    norm_density = density / np.median(positive_density) if len(positive_density) else density.copy()
    norm_spacing = spacing / np.median(positive_spacing) if len(positive_spacing) else spacing.copy()
    return {'density': density[inverse], 'spacing': spacing[inverse], 'normalized_density': norm_density[inverse],
            'normalized_spacing': norm_spacing[inverse], 'eigenvalues': eigenvalues[inverse],
            'shape': shape[inverse], 'normal': normals[inverse], 'valid': valid[inverse]}
