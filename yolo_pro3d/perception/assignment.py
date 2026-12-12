"""Deterministic size-aware anchor-free detection assignment."""
from dataclasses import dataclass

import torch

from .boxes import matrix_to_rotation_6d


@dataclass(frozen=True)
class DetectionAssignment:
    # -2 means ignore, -1 verified background, nonnegative values are class IDs.
    classes: torch.Tensor
    centers: torch.Tensor
    dimensions: torch.Tensor
    rotations: torch.Tensor
    matched_objects: torch.Tensor
    unmatched: tuple


def assign_targets(levels, targets, num_classes, *, max_positive=4, fallback_distance=0.5,
                   target_cells=4.0):
    """Assign each object to one level and up to max_positive nearby active sites.

    The selected level minimizes log-distance between box longest side and
    target_cells times voxel spacing. Site conflicts go to the closest object,
    then to the lower sample-local object index. Missing detection annotations
    ignore all sites for that sample. An explicit empty list is background.
    """
    if not levels or num_classes < 1 or max_positive < 1 or fallback_distance < 0 or target_cells <= 0:
        raise ValueError("invalid assignment parameters")
    indices = torch.cat([level.tensor.indices for level in levels])
    anchors = torch.cat([level.metric_centers().to(dtype=level.tensor.features.dtype) for level in levels])
    device = anchors.device
    counts = [len(level.tensor.indices) for level in levels]
    level_ids = torch.cat([torch.full((count,), index, device=device, dtype=torch.long)
                           for index, count in enumerate(counts)])
    classes = torch.full((len(anchors),), -2, dtype=torch.long, device=device)
    centers = torch.zeros((len(anchors), 3), dtype=anchors.dtype, device=device)
    dimensions = torch.zeros_like(centers)
    rotations = torch.eye(3, dtype=anchors.dtype, device=device).expand(len(anchors), 3, 3).clone()
    matched = torch.full((len(anchors),), -1, dtype=torch.long, device=device)
    candidates = []
    eligible_objects = []
    for batch_index, target in enumerate(targets):
        batch_mask = indices[:, 0] == batch_index
        if target.detections is None:
            continue
        if getattr(target, 'detection_complete', True):
            classes[batch_mask] = -1
        if any(not target.detection_valid[i] for i in range(len(target.detections))):
            # Unlocatable/unknown objects make negative labels unsafe in this sample.
            classes[batch_mask] = -2
        for object_id, box in enumerate(target.detections):
            if not target.detection_valid[object_id]:
                continue
            if box.frame is not None:
                for level in levels:
                    if hasattr(level, "grids") and box.frame != level.grids[batch_index].frame:
                        raise ValueError("detection box and feature level coordinate frames do not match")
            if box.class_id is None or not 0 <= box.class_id < num_classes:
                raise ValueError(f"detection class ID {box.class_id!r} outside configured taxonomy")
            center = torch.as_tensor(box.center, dtype=anchors.dtype, device=device)
            size = torch.as_tensor(box.size, dtype=anchors.dtype, device=device)
            rotation = torch.eye(3, dtype=anchors.dtype, device=device) if box.orientation is None else torch.as_tensor(box.orientation, dtype=anchors.dtype, device=device)
            if not torch.isfinite(center).all() or not torch.isfinite(size).all() or torch.any(size <= 0):
                raise ValueError("detection box center and dimensions must be finite and dimensions positive")
            matrix_to_rotation_6d(rotation)
            if box.visibility == 0:
                inside = (((anchors - center) @ rotation).abs() <= size / 2 + 1e-7).all(dim=1)
                classes[batch_mask & inside] = -2
                continue
            spacings = torch.tensor([level.effective_spacing[batch_index] for level in levels],
                                    dtype=anchors.dtype, device=device)
            selected = int(torch.argmin(torch.abs(torch.log(size.max() / (spacings * target_cells)))))
            valid = torch.nonzero(batch_mask & (level_ids == selected), as_tuple=False).flatten()
            eligible_objects.append((batch_index, object_id))
            if not len(valid):
                continue
            delta = anchors[valid] - center
            local = delta @ rotation
            distances = torch.linalg.vector_norm(delta, dim=1)
            inside = (local.abs() <= size / 2 + 1e-7).all(dim=1)
            possible = torch.nonzero(inside, as_tuple=False).flatten()
            if not len(possible):
                possible = torch.nonzero(distances <= fallback_distance, as_tuple=False).flatten()
            order = sorted(possible.tolist(), key=lambda i: (float(distances[i]), int(valid[i])))[:max_positive]
            for i in order:
                candidates.append((float(distances[i]), batch_index, object_id, int(valid[i]),
                                   box.class_id, center, size, rotation))
    assigned = set()
    for _, batch_index, object_id, index, class_id, center, size, rotation in sorted(candidates, key=lambda x: x[:4]):
        if index in assigned:
            continue
        assigned.add(index)
        classes[index] = class_id
        matched[index] = object_id
        centers[index], dimensions[index], rotations[index] = center, size, rotation
    observed = {(int(indices[i, 0]), int(matched[i])) for i in assigned}
    unmatched = tuple(item for item in eligible_objects if item not in observed)
    return DetectionAssignment(classes, centers, dimensions, rotations, matched, unmatched)
