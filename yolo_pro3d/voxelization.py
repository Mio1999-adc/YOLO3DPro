"""CPU voxelization and an opt-in bridge to spconv."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .geometry import finite_array, grid_coordinates
from .schema import CoordinateFrame

FEATURE_NAMES = (
    "point_count", "offset_x", "offset_y", "offset_z", "red", "green", "blue",
    "intensity", "has_rgb", "has_intensity",
)
MAX_INDEX = np.iinfo(np.int32).max


@dataclass(frozen=True)
class VoxelConfig:
    size: float = 0.1
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    include_density: bool = False

    def __post_init__(self):
        if type(self.size) not in (int, float) or not np.isfinite(self.size) or self.size <= 0:
            raise ValueError("voxel size must be a positive finite number")
        object.__setattr__(self, "origin", tuple(finite_array(self.origin, (3,), "voxel origin")))
        if self.bounds is not None:
            bounds = finite_array(self.bounds, (2, 3), "voxel bounds")
            if np.any(bounds[0] >= bounds[1]):
                raise ValueError("voxel bounds require strict minimum < maximum on each axis")
            object.__setattr__(self, "bounds", tuple(map(tuple, bounds)))
        if type(self.include_density) is not bool:
            raise ValueError("include_density must be boolean")


@dataclass(frozen=True)
class VoxelGrid:
    size: float
    origin: tuple[float, float, float]
    index_offset_xyz: NDArray[np.int64]
    spatial_shape: tuple[int, int, int]
    frame: CoordinateFrame | None

    def centers(self, indices_zyx) -> NDArray[np.float64]:
        """Recover centers in the grid's frame from rebased sparse indices."""
        indices = np.asarray(indices_zyx)
        if indices.ndim != 2 or indices.shape[1] != 3 or indices.dtype.kind not in "iu":
            raise ValueError("voxel indices must be an N × 3 integer ZYX array")
        if np.any(indices < 0) or np.any(indices >= self.spatial_shape):
            raise ValueError("voxel index outside spatial shape")
        signed_xyz = indices[:, ::-1].astype(np.int64) + self.index_offset_xyz
        with np.errstate(over="ignore", invalid="ignore"):
            centers = np.asarray(self.origin) + (signed_xyz + 0.5) * self.size
        return finite_array(centers, (len(indices), 3), "voxel centers")


@dataclass(frozen=True)
class VoxelizedCloud:
    coordinates: NDArray[np.int32]  # [batch, z, y, x], batch is zero for a single cloud
    features: NDArray[np.float32]
    feature_names: tuple[str, ...]
    grid: VoxelGrid
    point_to_voxel: NDArray[np.int64]
    grouped_point_indices: NDArray[np.int64]
    group_offsets: NDArray[np.int64]

    @property
    def spatial_shape(self) -> tuple[int, int, int]:
        return self.grid.spatial_shape

    @property
    def batch_size(self) -> int:
        return 1


@dataclass(frozen=True)
class SparseBatch:
    coordinates: NDArray[np.int32]
    features: NDArray[np.float32]
    feature_names: tuple[str, ...]
    spatial_shape: tuple[int, int, int]
    samples: tuple[VoxelizedCloud, ...]
    voxel_offsets: NDArray[np.int64]

    @property
    def batch_size(self) -> int:
        return len(self.samples)


def voxelize(xyz, config: VoxelConfig = VoxelConfig(), *, rgb=None, intensity=None,
             frame: CoordinateFrame | None = None) -> VoxelizedCloud:
    points = finite_array(xyz, (None, 3), "voxel points")
    if not len(points):
        raise ValueError("cannot voxelize an empty cloud")
    if config.bounds is not None:
        lower, upper = config.bounds
        outside = np.flatnonzero(np.any((points < lower) | (points >= upper), axis=1))
        if len(outside):
            raise ValueError(
                f"{len(outside)} point(s) outside half-open voxel bounds; first index {outside[0]}"
            )

    signed = grid_coordinates(points, config.size, config.origin)
    # Sort by Z, Y, X for deterministic sparse ordering and grouping.
    unique_zyx, inverse, counts = np.unique(
        signed[:, ::-1], axis=0, return_inverse=True, return_counts=True
    )
    offset_zyx = np.minimum(unique_zyx.min(axis=0), 0)
    rebased = unique_zyx - offset_zyx
    shape = rebased.max(axis=0) + 1
    if np.any(shape > MAX_INDEX):
        raise ValueError("voxel spatial shape exceeds int32 range; adjust voxel size or origin")
    grid = VoxelGrid(config.size, config.origin, offset_zyx[::-1], tuple(map(int, shape)), frame)
    coordinates = np.zeros((len(counts), 4), dtype=np.int32)
    coordinates[:, 1:] = rebased
    centers = grid.centers(rebased)

    features = np.zeros((len(counts), len(FEATURE_NAMES) + int(config.include_density)))
    features[:, 0] = counts
    # Divide by group count before accumulating to avoid a large intermediate sum.
    weights = 1.0 / counts[inverse]
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(features[:, 1:4], inverse, (points - centers[inverse]) * weights[:, None])
        if rgb is not None:
            rgb = finite_array(rgb, (len(points), 3), "voxel RGB")
            if np.any((rgb < 0) | (rgb > 255)):
                raise ValueError("voxel RGB values must be in [0, 255]")
            np.add.at(features[:, 4:7], inverse, rgb * weights[:, None])
            features[:, 8] = 1
        if intensity is not None:
            intensity = finite_array(intensity, (len(points),), "voxel intensity")
            np.add.at(features[:, 7], inverse, intensity * weights)
            features[:, 9] = 1
        if config.include_density:
            features[:, -1] = counts / np.float64(config.size)**3
        features = features.astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("voxel features exceed float32 range")

    names = (*FEATURE_NAMES, "point_density") if config.include_density else FEATURE_NAMES
    grouping = np.argsort(inverse, kind="stable")
    offsets = np.r_[0, np.cumsum(counts)]
    return VoxelizedCloud(coordinates, features, names, grid, inverse, grouping, offsets)


def collate_sparse(samples) -> SparseBatch:
    samples = tuple(samples)
    if not samples:
        raise ValueError("sparse batch must contain at least one sample")
    if len(samples) > MAX_INDEX:
        raise ValueError("sparse batch size exceeds int32 range")
    first = samples[0]
    coordinates, shapes, counts = [], [], []
    unit = first.grid.frame.unit if first.grid.frame is not None else None
    for batch_index, sample in enumerate(samples):
        sample_unit = sample.grid.frame.unit if sample.grid.frame is not None else None
        if sample.grid.size != first.grid.size or sample_unit != unit:
            raise ValueError("sparse batch requires common voxel size and coordinate units")
        if sample.feature_names != first.feature_names:
            raise ValueError("sparse batch requires a common feature layout")
        indices = sample.coordinates.copy()
        indices[:, 0] = batch_index
        coordinates.append(indices)
        shapes.append(sample.spatial_shape)
        counts.append(len(indices))
    return SparseBatch(
        np.concatenate(coordinates), np.concatenate([sample.features for sample in samples]),
        first.feature_names, tuple(map(int, np.max(shapes, axis=0))), samples,
        np.r_[0, np.cumsum(counts)],
    )


def validate_sparse(data: VoxelizedCloud | SparseBatch):
    """Validate sparse geometry, feature layout, and point-to-voxel mappings."""
    coordinates = data.coordinates
    if coordinates.ndim != 2 or coordinates.shape[1] != 4 or coordinates.dtype != np.int32:
        raise ValueError("sparse coordinates must be int32 with shape N × 4")
    if data.features.shape != (len(coordinates), len(data.feature_names)):
        raise ValueError("sparse features must match coordinates and feature names")
    if data.features.dtype != np.float32 or not np.isfinite(data.features).all():
        raise ValueError("sparse features must be finite float32 values")
    shape = np.asarray(data.spatial_shape)
    if shape.shape != (3,) or np.any(shape <= 0):
        raise ValueError("sparse spatial shape must have three positive dimensions")
    if (np.any(coordinates[:, 0] < 0) or np.any(coordinates[:, 0] >= data.batch_size)
            or np.any(coordinates[:, 1:] < 0) or np.any(coordinates[:, 1:] >= shape)):
        raise ValueError("sparse indices exceed batch or spatial bounds")
    if len(np.unique(coordinates, axis=0)) != len(coordinates):
        raise ValueError("sparse voxel coordinates must be unique")
    samples = data.samples if isinstance(data, SparseBatch) else (data,)
    for sample in samples:
        mapping = sample.point_to_voxel
        if mapping.ndim != 1 or mapping.dtype.kind not in "iu" or np.any(mapping >= len(sample.coordinates)):
            raise ValueError("point-to-voxel mapping contains invalid indices")
        if mapping.dtype.kind == "i" and np.any(mapping < 0):
            raise ValueError("point-to-voxel mapping contains invalid indices")
        grouped = sample.grouped_point_indices
        if not np.array_equal(np.sort(grouped), np.arange(len(mapping))):
            raise ValueError("voxel grouping does not contain each point exactly once")
        expected = np.r_[0, np.cumsum(np.bincount(mapping, minlength=len(sample.coordinates)))]
        if not np.array_equal(sample.group_offsets, expected):
            raise ValueError("voxel group offsets disagree with point-to-voxel mapping")
        if not np.array_equal(mapping[grouped], np.repeat(np.arange(len(sample.coordinates)), np.diff(expected))):
            raise ValueError("voxel groups disagree with point-to-voxel mapping")


def to_sparse_tensor(data: VoxelizedCloud | SparseBatch, *, device="cpu"):
    """Create an spconv tensor on the requested device without GPU work by default."""
    validate_sparse(data)
    import torch
    import spconv.pytorch as spconv

    device = torch.device(device)
    indices = torch.as_tensor(data.coordinates, dtype=torch.int32, device=device)
    features = torch.as_tensor(data.features, dtype=torch.float32, device=device)
    return spconv.SparseConvTensor(features, indices, list(data.spatial_shape), data.batch_size)
