"""Frame-aware sparse feature metadata and point retrieval."""
from dataclasses import dataclass

import numpy as np
import torch

from .coordinates import match_features
from yolo_pro3d.schema import CoordinateUnit


@dataclass(frozen=True)
class FeatureLevel:
    name: str
    tensor: object
    stride: int
    spatial_shape: tuple[int, int, int]
    grids: tuple

    @property
    def channels(self):
        return self.tensor.features.shape[1]

    def metric_centers(self):
        """Nominal receptive-field centers in metre or normalized model frames.

        Each 3x3 stride-2 padding-1 convolution centers output q on input 2q.
        This is a receptive-field anchor, not a unique contributing input point.
        Returned rows follow tensor.indices. Frame identifiers are in grids.
        """
        indices = self.tensor.indices
        if self.stride < 1 or torch.any(indices[:, 0] < 0) or torch.any(indices[:, 0] >= len(self.grids)):
            raise ValueError("invalid feature stride or batch indices")
        centers = torch.empty((len(indices), 3), dtype=torch.float64, device=indices.device)
        for index, grid in enumerate(self.grids):
            if grid.frame is None or grid.frame.unit not in (CoordinateUnit.METRE, CoordinateUnit.NORMALIZED):
                raise ValueError("feature coordinates require a known metre or normalized model frame")
            mask = indices[:, 0] == index
            xyz = indices[mask, 1:].flip(1).to(torch.float64) * self.stride
            offset = torch.as_tensor(np.asarray(grid.index_offset_xyz).copy(), device=indices.device)
            origin = torch.as_tensor(grid.origin, dtype=torch.float64, device=indices.device)
            centers[mask] = origin + (xyz + offset + 0.5) * grid.size
        return centers

    @property
    def effective_spacing(self):
        return tuple(grid.size * self.stride for grid in self.grids)


@dataclass(frozen=True)
class PointFeatures:
    features: torch.Tensor
    valid: torch.Tensor


@dataclass(frozen=True)
class FeatureOutput:
    backbone_features: dict
    neck_features: dict
    batch: object
    cad_context: tuple | None = None
    cloud_context: tuple | None = None
    cad_geometry: tuple | None = None
    sample_ids: tuple | None = None

    def original_resolution(self):
        return self.backbone_features["F0"]

    def point_features(self, sample_index):
        """Return original-point-aligned F0 rows and a retained/matched mask.

        Removed points are zero-filled and marked invalid. Duplicate and
        downsampled points removed by Phase 1 are not assigned a feature.
        """
        if self.cloud_context is None:
            raise ValueError("point feature retrieval requires cloud_context")
        if not 0 <= sample_index < self.batch.batch_size:
            raise IndexError("sample index outside batch")
        cloud = self.cloud_context[sample_index]
        sample = self.batch.samples[sample_index]
        if len(sample.point_to_voxel) != len(cloud.xyz):
            raise ValueError("processed points and voxel mapping have different lengths")
        level = self.original_resolution().tensor
        coords = torch.as_tensor(sample.coordinates, dtype=torch.int32, device=level.indices.device).clone()
        coords[:, 0] = sample_index
        voxel_features, voxel_valid = match_features(level.indices, level.features, coords, return_mask=True)
        point_to_voxel = torch.as_tensor(sample.point_to_voxel, dtype=torch.long, device=level.indices.device)
        retained = torch.as_tensor(cloud.retained_indices, dtype=torch.long, device=level.indices.device)
        features = level.features.new_zeros((cloud.report.original_count, level.features.shape[1]))
        valid = torch.zeros(cloud.report.original_count, dtype=torch.bool, device=level.indices.device)
        features[retained] = voxel_features[point_to_voxel]
        valid[retained] = voxel_valid[point_to_voxel]
        return PointFeatures(features, valid)
