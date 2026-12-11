"""Decoupled sparse detection and point-level segmentation heads."""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class DetectionPredictions:
    levels: tuple
    logits: torch.Tensor
    boxes: torch.Tensor
    anchors: torch.Tensor
    spacing: torch.Tensor
    indices: torch.Tensor


@dataclass(frozen=True)
class PointPredictions:
    semantic_logits: torch.Tensor
    embeddings: torch.Tensor
    center_offsets: torch.Tensor
    points: torch.Tensor
    original_indices: torch.Tensor
    batch_index: int
    features: torch.Tensor


@dataclass(frozen=True)
class PerceptionPredictions:
    detection: DetectionPredictions
    points: tuple
    features: object


class DetectionHead(nn.Module):
    def __init__(self, input_channels, num_classes, width=64):
        super().__init__()
        if num_classes < 1 or width < 1:
            raise ValueError("class count and head width must be positive")
        self.shared = nn.ModuleList([nn.Sequential(nn.Linear(c, width), nn.LayerNorm(width), nn.ReLU())
                                     for c in input_channels])
        self.classifier = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, num_classes))
        self.regressor = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 12))

    def forward(self, levels):
        if len(levels) != len(self.shared):
            raise ValueError("detection feature level count does not match head configuration")
        logits, boxes, anchors, spacing, indices = [], [], [], [], []
        for level, projection in zip(levels, self.shared):
            features = projection(level.tensor.features)
            logits.append(self.classifier(features))
            boxes.append(self.regressor(features))
            anchors.append(level.metric_centers().to(dtype=features.dtype))
            indices.append(level.tensor.indices)
            per_sample = torch.tensor(level.effective_spacing, dtype=features.dtype, device=features.device)
            spacing.append(per_sample[level.tensor.indices[:, 0].long()])
        return DetectionPredictions(tuple(levels), torch.cat(logits), torch.cat(boxes),
                                    torch.cat(anchors), torch.cat(spacing), torch.cat(indices))


class PointHead(nn.Module):
    def __init__(self, input_channels, semantic_classes, width=64, embedding_dim=16):
        super().__init__()
        if min(semantic_classes, width, embedding_dim) < 1:
            raise ValueError("point head dimensions must be positive")
        self.refine = nn.Sequential(nn.Linear(input_channels + 3, width), nn.LayerNorm(width), nn.ReLU(),
                                    nn.Linear(width, width), nn.ReLU())
        self.semantic = nn.Linear(width, semantic_classes)
        self.embedding = nn.Linear(width, embedding_dim)
        self.offset = nn.Linear(width, 3)

    def forward(self, output):
        results = []
        for sample_index, cloud in enumerate(output.cloud_context):
            retrieved = output.point_features(sample_index)
            retained = torch.as_tensor(cloud.retained_indices, dtype=torch.long, device=retrieved.features.device)
            valid = retrieved.valid[retained]
            retained = retained[valid]
            point_mask = valid.detach().cpu().numpy()
            points = torch.as_tensor(cloud.xyz[point_mask], dtype=retrieved.features.dtype,
                                     device=retrieved.features.device)
            sample = output.batch.samples[sample_index]
            grid_indices = sample.coordinates[sample.point_to_voxel[point_mask], 1:]
            centers = torch.as_tensor(sample.grid.centers(grid_indices), dtype=points.dtype, device=points.device)
            refined = self.refine(torch.cat((retrieved.features[retained], points - centers), dim=1))
            results.append(PointPredictions(self.semantic(refined), self.embedding(refined),
                                            self.offset(refined), points, retained, sample_index, refined))
        return tuple(results)
