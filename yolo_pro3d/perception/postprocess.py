"""Class-aware oriented suppression and deterministic instance grouping."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .boxes import oriented_iou


@dataclass(frozen=True)
class BoxPrediction:
    sample: int
    class_id: int
    score: float
    center: np.ndarray
    dimensions: np.ndarray
    rotation: np.ndarray


def oriented_nms(boxes, threshold=0.25, max_candidates=200):
    if not 0 <= threshold <= 1 or max_candidates < 1:
        raise ValueError("NMS threshold must be in [0, 1] and max candidates positive")
    boxes = tuple(boxes)
    for box in boxes:
        if not np.isfinite(box.score) or not 0 <= box.score <= 1 or box.class_id < 0 or box.sample < 0:
            raise ValueError("invalid detection score, class or sample index")
        # Validate rotations and dimensions even when there is only one box.
        oriented_iou(box.center, box.dimensions, box.rotation, box.center, box.dimensions, box.rotation)
    order = []
    for sample in sorted({box.sample for box in boxes}):
        sample_indices = [i for i, box in enumerate(boxes) if box.sample == sample]
        order.extend(sorted(sample_indices, key=lambda i: (-boxes[i].score, i))[:max_candidates])
    kept = []
    for index in order:
        box = boxes[index]
        suppressed = False
        for other_index in kept:
            other = boxes[other_index]
            if box.sample != other.sample or box.class_id != other.class_id:
                continue
            extent = np.abs(box.rotation) @ (box.dimensions / 2)
            other_extent = np.abs(other.rotation) @ (other.dimensions / 2)
            if np.any(np.abs(box.center - other.center) >= extent + other_extent):
                continue
            if oriented_iou(box.center, box.dimensions, box.rotation,
                            other.center, other.dimensions, other.rotation) > threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(index)
    return kept


def group_instances(points, classes, embeddings, offsets, *, radius=0.5, embedding_threshold=1.0,
                    background_class=0, min_points=1):
    """Connected components of same-class predicted centers with embedding gating.

    Inputs represent one sample. IDs are local and assigned by first point order.
    """
    points, embeddings, offsets, classes = map(np.asarray, (points, embeddings, offsets, classes))
    n = len(points)
    if points.shape != (n, 3) or offsets.shape != (n, 3) or embeddings.ndim != 2 or len(embeddings) != n or classes.shape != (n,):
        raise ValueError("instance grouping inputs must have consistent point dimensions")
    if not all(np.isfinite(a).all() for a in (points, embeddings, offsets)):
        raise ValueError("instance grouping inputs must be finite")
    if radius <= 0 or embedding_threshold < 0 or min_points < 1:
        raise ValueError("invalid instance grouping thresholds")
    ids = np.full(n, -1, dtype=np.int64)
    next_id = 0
    predicted_centers = points + offsets
    for class_id in np.unique(classes):
        if class_id == background_class or class_id < 0:
            continue
        selected = np.flatnonzero(classes == class_id)
        parent = np.arange(len(selected))
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in sorted(cKDTree(predicted_centers[selected]).query_pairs(radius)):
            if np.linalg.norm(embeddings[selected[a]] - embeddings[selected[b]]) <= embedding_threshold:
                left, right = root(a), root(b)
                parent[right] = left
        clusters = {}
        for local, original in enumerate(selected):
            clusters.setdefault(root(local), []).append(original)
        for members in sorted(clusters.values(), key=lambda group: group[0]):
            if len(members) >= min_points:
                ids[members] = next_id
                next_id += 1
    return ids


@dataclass(frozen=True)
class ObservedObject:
    sample: int
    sample_id: str | None
    instance_id: int
    class_id: int
    segmentation_confidence: float
    detection: BoxPrediction | None
    original_point_indices: np.ndarray
    points: np.ndarray
    centroid: np.ndarray
    prism: object
    pooled_features: np.ndarray
    frame: object


@dataclass(frozen=True)
class ScenePredictions:
    detections: tuple
    objects: tuple
    unmatched_detections: tuple
    semantic_classes: tuple
    instance_ids: tuple
    cad_context: object


def decode_scene(predictions, *, confidence_threshold=0.25, nms_threshold=0.25,
                 max_candidates=200, grouping_radius=0.5, embedding_threshold=1.0):
    """Decode predictions without annotations. Object coordinates stay in model frames."""
    import torch
    from yolo_pro3d.alignment import prism_from_points
    from .boxes import decode_boxes
    if not 0 <= confidence_threshold <= 1 or max_candidates < 1:
        raise ValueError("invalid detection confidence threshold or candidate limit")
    head = predictions.detection
    with torch.no_grad():
        scores, classes = torch.sigmoid(head.logits).max(dim=1)
        selected = []
        for sample in torch.unique(head.indices[:, 0], sorted=True):
            sample_rows = torch.nonzero((scores >= confidence_threshold) & (head.indices[:, 0] == sample),
                                        as_tuple=False).flatten()
            selected.append(sample_rows[torch.argsort(scores[sample_rows], descending=True, stable=True)[:max_candidates]])
        selected = torch.cat(selected) if selected else torch.empty(0, dtype=torch.long, device=scores.device)
        centers, dims, rotations = decode_boxes(head.anchors[selected], head.spacing[selected], head.boxes[selected])
    boxes = []
    for index, center, size, rotation in zip(selected.tolist(), centers.cpu().numpy(), dims.cpu().numpy(), rotations.cpu().numpy()):
        boxes.append(BoxPrediction(int(head.indices[index, 0]), int(classes[index]), float(scores[index]), center, size, rotation))
    boxes = tuple(boxes[i] for i in oriented_nms(boxes, nms_threshold, max_candidates))
    objects, groups, used, semantic_all, instance_all = [], [], set(), [], []
    for point in predictions.points:
        probabilities = torch.softmax(point.semantic_logits, dim=1).detach().cpu().numpy()
        classes = probabilities.argmax(axis=1)
        points = point.points.detach().cpu().numpy()
        embeddings = point.embeddings.detach().cpu().numpy()
        offsets = point.center_offsets.detach().cpu().numpy()
        grouping = group_instances(points, classes, embeddings, offsets, radius=grouping_radius,
                                   embedding_threshold=embedding_threshold)
        semantic_all.append(classes)
        instance_all.append(grouping)
        for instance in np.unique(grouping[grouping >= 0]):
            mask = grouping == instance
            class_id = int(classes[mask][0])
            cloud = predictions.features.cloud_context[point.batch_index]
            feature_values = point.features[torch.as_tensor(mask, device=point.features.device)].detach().cpu().numpy()
            geometry = points[mask]
            groups.append((point, instance, class_id, probabilities, classes, mask, cloud, feature_values, geometry))
    # Maximize total contained point count across all groups and detections.
    # Confidence breaks equal-count ties. Zero-overlap pairs stay unmatched.
    matches = {}
    if groups and boxes:
        from scipy.optimize import linear_sum_assignment
        scores = np.zeros((len(groups), len(boxes)))
        for group_index, (point, _, class_id, _, _, _, _, _, geometry) in enumerate(groups):
            for box_index, box in enumerate(boxes):
                if box.sample == point.batch_index and box.class_id == class_id:
                    local = (geometry - box.center) @ box.rotation
                    count = int(np.all(np.abs(local) <= box.dimensions / 2 + 1e-8, axis=1).sum())
                    if count:
                        scores[group_index, box_index] = count + box.score * 1e-3
        rows, columns = linear_sum_assignment(-scores)
        for row, column in zip(rows, columns):
            if scores[row, column] > 0:
                matches[int(row)] = int(column)
                used.add(int(column))
    for index, (point, instance, class_id, probabilities, classes, mask, cloud, feature_values, geometry) in enumerate(groups):
        match = matches.get(index)
        objects.append(ObservedObject(
            point.batch_index,
            None if predictions.features.sample_ids is None else predictions.features.sample_ids[point.batch_index],
            int(instance), class_id, float(probabilities[mask, class_id].mean()),
            None if match is None else boxes[match], point.original_indices.detach().cpu().numpy()[mask],
            geometry, geometry.mean(axis=0), prism_from_points(str(instance), geometry, cloud.coordinates.model),
            np.concatenate((feature_values.mean(axis=0), feature_values.max(axis=0))), cloud.coordinates.model,
        ))
    return ScenePredictions(boxes, tuple(objects), tuple(box for i, box in enumerate(boxes) if i not in used),
                            tuple(semantic_all), tuple(instance_all), predictions.features.cad_context)
