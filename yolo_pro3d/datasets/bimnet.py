"""Read the BIMNet seven-column native point cloud described by its authors."""
from pathlib import Path
import numpy as np

from .taxonomy import bimnet_class


def load_native_points(path):
    path = Path(path)
    try:
        values = np.loadtxt(path, dtype=np.float64, ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path}: cannot read BIMNet XYZ RGB label rows: {exc}') from exc
    if values.ndim != 2 or values.shape[1] != 7 or not len(values):
        raise ValueError(f'{path}: expected nonempty rows of x y z r g b label')
    if not np.isfinite(values).all():
        raise ValueError(f'{path}: all point attributes must be finite')
    if np.any((values[:, 3:6] < 0) | (values[:, 3:6] > 255)):
        raise ValueError(f'{path}: RGB values must be in [0, 255]')
    labels = values[:, 6]
    if np.any(labels != np.floor(labels)) or np.any((labels < 0) | (labels > 13)):
        raise ValueError(f'{path}: semantic labels must be integer IDs in 0..13')
    source = labels.astype(np.int64)
    mapped = np.asarray([bimnet_class(int(label)) for label in source], dtype=np.int64)
    return values[:, :3], values[:, 3:6], source, mapped


def building_identity(scan_id):
    """Group published floor suffixes by the documented three-character scan ID."""
    if not isinstance(scan_id, str) or len(scan_id) < 3 or not scan_id[:3].isalnum():
        raise ValueError('BIMNet scan ID must begin with three alphanumeric characters')
    return scan_id[:3]
