"""Masked multi-task losses with sample-local instance supervision."""
import torch
import torch.nn.functional as F

from .assignment import assign_targets
from .boxes import decode_boxes


def discriminative_embedding_loss(embeddings, labels, *, margin=1.0):
    if embeddings.ndim != 2 or labels.shape != (len(embeddings),):
        raise ValueError("embeddings and instance labels must have matching point counts")
    valid = labels >= 0
    embeddings, labels = embeddings[valid], labels[valid]
    if not len(labels):
        return embeddings.sum() * 0
    ids = torch.unique(labels)
    means = torch.stack([embeddings[labels == item].mean(0) for item in ids])
    compactness = torch.stack([(embeddings[labels == item] - center).square().sum(1).mean()
                               for item, center in zip(ids, means)]).mean()
    if len(ids) < 2:
        return compactness
    distances = torch.pdist(means)
    return compactness + F.relu(margin - distances).square().mean()


def multitask_loss(predictions, prepared, num_classes, *, weights=None, max_positive=4,
                   fallback_distance=0.5, background_class=0):
    weights = {} if weights is None else weights
    detection = predictions.detection
    assigned = assign_targets(detection.levels, [item.targets for item in prepared], num_classes,
                              max_positive=max_positive, fallback_distance=fallback_distance)
    zero = detection.logits.sum() * 0
    valid, positive = assigned.classes >= -1, assigned.classes >= 0
    classification = zero
    if valid.any():
        labels = torch.zeros_like(detection.logits)
        rows = torch.nonzero(positive, as_tuple=False).flatten()
        labels[rows, assigned.classes[rows]] = 1
        bce = F.binary_cross_entropy_with_logits(detection.logits[valid], labels[valid], reduction="none")
        probability = torch.sigmoid(detection.logits[valid])
        pt = torch.where(labels[valid] > 0, probability, 1 - probability)
        # Sparse feature grids can contain far more background than positive
        # sites. Balance positive class terms without promoting missing labels.
        positive_weight = (valid.sum() / positive.sum().clamp_min(1)).clamp(max=20)
        class_weights = torch.where(labels[valid] > 0, positive_weight, 1.0)
        classification = (class_weights * (1 - pt).square() * bce).sum() / valid.sum()
    center_loss = dim_loss = rotation_loss = zero
    if positive.any():
        center, dims, rotation = decode_boxes(detection.anchors[positive], detection.spacing[positive],
                                               detection.boxes[positive])
        center_loss = F.smooth_l1_loss((center - assigned.centers[positive]) / detection.spacing[positive, None],
                                       torch.zeros_like(center))
        dim_loss = F.smooth_l1_loss(torch.log(dims), torch.log(assigned.dimensions[positive]))
        # A 180-degree flip about any local box axis describes the same cuboid.
        signs = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]],
                             dtype=rotation.dtype, device=rotation.device)
        equivalent = assigned.rotations[positive, None] * signs[None, :, None, :]
        rotation_loss = ((rotation[:, None] - equivalent).square().mean(dim=(-1, -2))).min(dim=1).values.mean()
    semantic_losses, embedding_losses, offset_losses = [], [], []
    semantic_count = instance_count = 0
    for point in predictions.points:
        sample = prepared[point.batch_index]
        processed = torch.as_tensor(sample.cloud.original_to_filtered[point.original_indices.detach().cpu().numpy()],
                                    dtype=torch.long, device=point.points.device)
        labels = torch.as_tensor(sample.targets.segmentation.point_semantic, dtype=torch.long, device=point.points.device)[processed]
        instances = torch.as_tensor(sample.targets.segmentation.point_instance, dtype=torch.long, device=point.points.device)[processed]
        semantic_valid = labels >= 0
        if semantic_valid.any():
            if torch.any(labels[semantic_valid] >= point.semantic_logits.shape[1]):
                raise ValueError("semantic class ID outside configured taxonomy")
            semantic_losses.append(F.cross_entropy(point.semantic_logits[semantic_valid], labels[semantic_valid], reduction="sum"))
            semantic_count += int(semantic_valid.sum())
        instance_valid = (instances >= 0) & semantic_valid & (labels != background_class)
        if instance_valid.any():
            instance_count += int(instance_valid.sum())
            embedding_losses.append(discriminative_embedding_loss(point.embeddings[instance_valid], instances[instance_valid]))
            for instance_id in torch.unique(instances[instance_valid]):
                mask = instance_valid & (instances == instance_id)
                observed_center = point.points[mask].mean(0)
                offset_losses.append(F.smooth_l1_loss(point.center_offsets[mask], observed_center - point.points[mask], reduction="sum"))
    semantic = sum(semantic_losses, zero) / max(semantic_count, 1)
    instance = sum(embedding_losses, zero) / max(len(embedding_losses), 1)
    offset = sum(offset_losses, zero) / max(instance_count * 3, 1)
    losses = {"classification": classification, "center": center_loss, "dimension": dim_loss,
              "rotation": rotation_loss, "semantic": semantic, "instance": instance, "offset": offset}
    total = sum((weights.get(name, 1.0) * value for name, value in losses.items()), zero)
    return total, losses, {"valid_detection": int(valid.sum()), "positive": int(positive.sum()),
                          "unmatched": len(assigned.unmatched), "semantic_points": semantic_count,
                          "instance_points": instance_count}
