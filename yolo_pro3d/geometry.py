"""Validation shared by dataset readers."""

import numpy as np


def finite_array(values, shape, label):
    if isinstance(values, list):
        # Object conversion lets us detect mixed booleans and numbers before
        # NumPy implicitly coerces booleans to integers.
        entries = np.asarray(values, dtype=object)
        if any(type(entry) not in (int, float) for entry in entries.flat):
            raise ValueError(f"{label} must contain real numbers in a rectangular array")
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a rectangular numeric array") from exc
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{label} must contain real numbers")
    if array.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(array.shape, shape)
    ):
        expected_shape = " × ".join("N" if dim is None else str(dim) for dim in shape)
        raise ValueError(f"{label} must have shape {expected_shape}; got {array.shape}")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values")
    return array


def validate_rotation(values):
    rotation = finite_array(values, (3, 3), "rotation matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        if not (
            np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
            and np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-6)
        ):
            raise ValueError("expected an orthonormal rotation with determinant +1")
    return rotation


def validate_matrix(values, *, rigid=False):
    matrix = finite_array(values, (4, 4), "transform matrix")
    if not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8):
        raise ValueError("transform matrix must have last row [0, 0, 0, 1]")
    linear = matrix[:3, :3]
    if rigid:
        validate_rotation(linear)
    elif np.linalg.slogdet(linear)[0] == 0:
        raise ValueError("scene transform must have an invertible linear part")
    return matrix


def validate_mesh(mesh):
    vertices = finite_array(mesh.vertices, (None, 3), "mesh vertices")
    faces = np.asarray(mesh.faces)
    if len(vertices) < 3 or not faces.size:
        raise ValueError("mesh must contain at least three vertices and one triangle")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
        raise ValueError("mesh faces must be an N × 3 integer array")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("mesh face references a vertex outside the vertex array")
    triangles = vertices[faces]
    with np.errstate(over="ignore", invalid="ignore"):
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if not np.isfinite(normals).all() or np.any(np.all(normals == 0, axis=1)):
        raise ValueError("mesh contains degenerate triangles or triangle areas outside numeric range")


def validate_bounds(points):
    with np.errstate(over="ignore"):
        extent = points.max(axis=0) - points.min(axis=0)
    if not np.isfinite(extent).all():
        raise ValueError("geometry bounds span exceeds the numeric range")


def grid_coordinates(points, size, origin):
    """Compute safe signed XYZ grid coordinates before sparse index rebasing."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        cells = np.floor((points - origin) / size)
    if not np.isfinite(cells).all() or np.any(np.abs(cells) >= 2**52):
        raise ValueError("voxel coordinates exceed safe numeric range; adjust voxel size or origin")
    return cells.astype(np.int64)
