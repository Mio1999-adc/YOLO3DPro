"""Read LivingBIM segmented object point files in their native coordinates."""
from pathlib import Path
import numpy as np

from .taxonomy import CLASSES


def read_segment(path):
    path = Path(path)
    try:
        data = np.loadtxt(path, dtype=np.float64, ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path}: unable to read native segment: {exc}') from exc
    if data.ndim != 2 or data.shape[1] != 7 or not len(data) or not np.isfinite(data).all():
        raise ValueError(f'{path}: expected nonempty finite XYZ RGB intensity rows')
    if np.any((data[:, 3:6] < 0) | (data[:, 3:6] > 255)):
        raise ValueError(f'{path}: RGB values must be in [0, 255]')
    original_class = path.stem.rsplit('_', 1)[0].lower()
    aliases = {'wall': 'wall', 'column': 'column', 'beam': 'beam', 'door': 'door',
               'window': 'window', 'roof': 'roof'}
    category = aliases.get(original_class)
    return {'xyz': data[:, :3], 'rgb': data[:, 3:6], 'intensity': data[:, 6],
            'source_class': original_class, 'semantic_id': CLASSES.index(category) if category else -1,
            'object_id': path.stem}
