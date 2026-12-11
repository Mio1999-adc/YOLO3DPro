"""Full-SO(3) box representations and CPU oriented intersection."""
import itertools

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import ConvexHull, QhullError


def rotation_6d_to_matrix(values):
    """Decode the first two rotation columns, using a stable degenerate fallback."""
    if values.shape[-1] != 6 or not torch.isfinite(values).all():
        raise ValueError("rotation representation must contain six finite values")
    original_dtype = values.dtype
    # Collinear predicted vectors can lose orthogonality in float32. Perform
    # the projection in float64 and use a stable fallback near degeneracy.
    work = values.to(torch.float64) if values.dtype in (torch.float16, torch.float32, torch.bfloat16) else values
    a, b = work[..., :3], work[..., 3:]
    e1 = torch.zeros_like(a)
    e1[..., 0] = 1
    first = torch.where(torch.linalg.vector_norm(a, dim=-1, keepdim=True) > 1e-8,
                        F.normalize(a, dim=-1, eps=1e-8), e1)
    orthogonal = b - (b * first).sum(dim=-1, keepdim=True) * first
    axis = F.one_hot(first.abs().argmin(dim=-1), 3).to(work.dtype)
    fallback = axis - (axis * first).sum(dim=-1, keepdim=True) * first
    second = torch.where(torch.linalg.vector_norm(orthogonal, dim=-1, keepdim=True) >
                         1e-8 + 1e-6 * torch.linalg.vector_norm(b, dim=-1, keepdim=True),
                         F.normalize(orthogonal, dim=-1, eps=1e-8),
                         F.normalize(fallback, dim=-1, eps=1e-8))
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1).to(original_dtype)


def matrix_to_rotation_6d(matrix):
    if matrix.shape[-2:] != (3, 3) or not torch.isfinite(matrix).all():
        raise ValueError("rotation matrix must be finite and 3 × 3")
    eye = torch.eye(3, dtype=matrix.dtype, device=matrix.device)
    if not torch.allclose(matrix.transpose(-2, -1) @ matrix, eye.expand_as(matrix), atol=1e-5, rtol=0):
        raise ValueError("rotation matrix must be orthonormal")
    if not torch.allclose(torch.linalg.det(matrix), torch.ones_like(torch.linalg.det(matrix)), atol=1e-5, rtol=0):
        raise ValueError("rotation matrix must have determinant +1")
    return torch.cat((matrix[..., :, 0], matrix[..., :, 1]), dim=-1)


def encode_boxes(anchors, spacing, centers, dimensions, rotations):
    if torch.any(dimensions <= 0) or not torch.isfinite(dimensions).all():
        raise ValueError("box dimensions must be positive and finite")
    if torch.any(spacing <= 0) or not torch.isfinite(spacing).all():
        raise ValueError("feature spacing must be positive and finite")
    return torch.cat(((centers - anchors) / spacing[..., None],
                      torch.log(dimensions / spacing[..., None]), matrix_to_rotation_6d(rotations)), dim=-1)


def decode_boxes(anchors, spacing, values):
    if values.shape[-1] != 12 or not torch.isfinite(values).all():
        raise ValueError("box predictions must have twelve finite channels")
    if torch.any(spacing <= 0) or not torch.isfinite(spacing).all():
        raise ValueError("feature spacing must be positive and finite")
    centers = anchors + values[..., :3] * spacing[..., None]
    dimensions = torch.exp(values[..., 3:6].clamp(-12, 12)) * spacing[..., None]
    rotations = rotation_6d_to_matrix(values[..., 6:])
    return centers, dimensions, rotations


def oriented_iou(center_a, size_a, rotation_a, center_b, size_b, rotation_b, tolerance=1e-8):
    """Intersection of arbitrary oriented cuboids via plane triples and convex hull."""
    from yolo_pro3d.geometry import finite_array, validate_rotation
    centers = [finite_array(x, (3,), "box center") for x in (center_a, center_b)]
    sizes = [finite_array(x, (3,), "box size") for x in (size_a, size_b)]
    rotations = [validate_rotation(x) for x in (rotation_a, rotation_b)]
    if any(np.any(size <= 0) for size in sizes):
        raise ValueError("box dimensions must be positive")
    normals, limits = [], []
    for center, size, rotation in zip(centers, sizes, rotations):
        for axis, half in zip(rotation.T, size / 2):
            normals.extend((axis, -axis))
            limits.extend((axis @ center + half, -axis @ center + half))
    normals, limits = np.asarray(normals), np.asarray(limits)
    vertices = []
    for indices in itertools.combinations(range(12), 3):
        matrix = normals[list(indices)]
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        point = np.linalg.solve(matrix, limits[list(indices)])
        if np.all(normals @ point <= limits + tolerance):
            vertices.append(point)
    if len(vertices) < 4:
        return 0.0
    try:
        intersection = ConvexHull(np.unique(np.round(vertices, decimals=10), axis=0)).volume
    except QhullError:
        return 0.0
    union = np.prod(sizes[0]) + np.prod(sizes[1]) - intersection
    return float(np.clip(intersection / union, 0, 1))
