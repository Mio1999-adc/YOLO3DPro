"""Coordinate-aware sparse feature operations using PyTorch tensor primitives."""
import torch


def validate_coordinates(coords, shape, batch_size):
    if coords.ndim != 2 or coords.shape[1] != 4 or coords.dtype != torch.int32:
        raise ValueError("coordinates must be int32 [N, 4] in batch, z, y, x order")
    if len(shape) != 3 or any(int(value) <= 0 for value in shape) or batch_size < 1:
        raise ValueError("invalid spatial shape or batch size")
    if len(coords):
        limits = torch.tensor([batch_size, *shape], device=coords.device)
        if torch.any(coords < 0) or torch.any(coords.to(torch.int64) >= limits):
            raise ValueError("coordinates exceed batch or spatial bounds")
        if len(torch.unique(coords, dim=0)) != len(coords):
            raise ValueError("duplicate sparse coordinates")


def match_features(source_coords, source_features, target_coords, *, return_mask=False):
    """Match full BZYX keys to target order; missing keys receive zeros.

    Uses torch.unique on coordinate rows, avoiding packed integer hash overflow.
    Work and memory are proportional to the number of source and target rows,
    with sorting cost controlled by the PyTorch backend.
    """
    if source_coords.device != target_coords.device or source_features.device != source_coords.device:
        raise ValueError("coordinates and features must share a device")
    if source_coords.dtype != torch.int32 or target_coords.dtype != torch.int32:
        raise ValueError("coordinates must be int32")
    if source_coords.ndim != 2 or target_coords.ndim != 2 or source_coords.shape[1] != 4 or target_coords.shape[1] != 4:
        raise ValueError("coordinates must have shape [N, 4]")
    if source_features.ndim != 2 or len(source_coords) != len(source_features):
        raise ValueError("source coordinates and features must have matching rows")
    if len(torch.unique(source_coords, dim=0)) != len(source_coords):
        raise ValueError("source coordinates must be unique")
    if not len(source_coords):
        values = source_features.new_zeros((len(target_coords), source_features.shape[1]))
        mask = torch.zeros(len(target_coords), dtype=torch.bool, device=target_coords.device)
        return (values, mask) if return_mask else values
    _, inverse = torch.unique(torch.cat((source_coords, target_coords)), dim=0, return_inverse=True)
    source_ids, target_ids = inverse[:len(source_coords)], inverse[len(source_coords):]
    table = torch.full((int(inverse.max()) + 1,), -1, dtype=torch.long, device=source_coords.device)
    table[source_ids] = torch.arange(len(source_coords), device=source_coords.device)
    matches = table[target_ids]
    mask = matches >= 0
    values = source_features[matches.clamp_min(0)] * mask.unsqueeze(1)
    return (values, mask) if return_mask else values


def fuse_on_target(target_coords, target_features, source_coords, source_features, *, mode):
    """Fuse matching source features onto target rows, zero-filling missing keys."""
    if target_features.ndim != 2 or len(target_features) != len(target_coords):
        raise ValueError("target coordinates and features must have matching rows")
    aligned = match_features(source_coords, source_features, target_coords)
    if mode == "concat":
        return torch.cat((target_features, aligned), dim=1)
    if mode == "add":
        if target_features.shape[1] != aligned.shape[1]:
            raise ValueError("addition requires matching feature channels")
        return target_features + aligned
    raise ValueError("fusion mode must be 'add' or 'concat'")
