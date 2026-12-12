"""CPU geometry cleaning, unit conversion and feature extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .geometry import finite_array, grid_coordinates, validate_bounds
from .schema import CADDesign, CoordinateFrame, CoordinateUnit, RigidTransform, UAVObservation

METRES_PER_UNIT = {
    CoordinateUnit.METRE: 1.0,
    CoordinateUnit.CENTIMETRE: 0.01,
    CoordinateUnit.MILLIMETRE: 0.001,
    CoordinateUnit.FOOT: 0.3048,
    CoordinateUnit.INCH: 0.0254,
}
GLOBAL_FEATURES = ("bounds", "centroid", "extents", "covariance", "pca")
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class PreprocessConfig:
    convert_to_metres: bool = True
    remove_duplicates: bool = True
    outlier_std_ratio: float | None = None
    downsample_size: float | None = None
    neighbors: int = 16
    estimate_normals: bool = False
    estimate_density: bool = False
    features: tuple[str, ...] = GLOBAL_FEATURES
    seed: int | None = None
    model_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        for name in ("convert_to_metres", "remove_duplicates", "estimate_normals", "estimate_density"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("outlier_std_ratio", "downsample_size"):
            value = getattr(self, name)
            if value is not None and (
                type(value) not in (int, float) or not np.isfinite(value) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number")
        if type(self.neighbors) is not int or self.neighbors < 1:
            raise ValueError("neighbors must be a positive integer")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(self.features, (list, tuple)) or any(
            name not in GLOBAL_FEATURES for name in self.features
        ):
            raise ValueError(f"features must be a list of selections from {GLOBAL_FEATURES}")
        origin = finite_array(self.model_origin, (3,), "model_origin")
        object.__setattr__(self, "features", tuple(self.features))
        object.__setattr__(self, "model_origin", tuple(origin))


@dataclass(frozen=True)
class CoordinateMapping:
    original: CoordinateFrame
    working_to_model: RigidTransform
    unit_scale: float

    @property
    def working(self) -> CoordinateFrame:
        return self.working_to_model.source

    @property
    def model(self) -> CoordinateFrame:
        return self.working_to_model.target

    def to_working(self, points) -> FloatArray:
        points = finite_array(points, (None, 3), "original coordinates")
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = points * self.unit_scale
        return finite_array(scaled, (None, 3), "working coordinates")

    def to_model(self, points) -> FloatArray:
        return self.working_to_model.apply(self.to_working(points))

    def from_model(self, points) -> FloatArray:
        with np.errstate(over="ignore", invalid="ignore"):
            native = self.working_to_model.inverse().apply(points) / self.unit_scale
        return finite_array(native, (None, 3), "original coordinates")


@dataclass(frozen=True)
class GeometryFeatures:
    bounds: FloatArray | None = None
    centroid: FloatArray | None = None
    extents: FloatArray | None = None
    covariance: FloatArray | None = None
    eigenvalues: FloatArray | None = None
    eigenvectors: FloatArray | None = None
    density: FloatArray | None = None
    normals: FloatArray | None = None
    normal_valid: NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class CleaningReport:
    original_count: int
    nonfinite_xyz: int
    duplicates: int
    outliers: int
    downsampled: int

    @property
    def valid_count(self) -> int:
        return self.original_count - self.nonfinite_xyz - self.duplicates - self.outliers - self.downsampled


@dataclass(frozen=True)
class ProcessedCloud:
    xyz: FloatArray
    rgb: FloatArray | None
    intensity: FloatArray | None
    retained_indices: IntArray
    original_to_filtered: IntArray
    coordinates: CoordinateMapping
    features: GeometryFeatures
    report: CleaningReport


@dataclass(frozen=True)
class ProcessedCADComponent:
    component_id: str
    vertices: FloatArray
    features: GeometryFeatures


@dataclass(frozen=True)
class ProcessedCAD:
    original_frame: CoordinateFrame
    working_frame: CoordinateFrame
    unit_scale: float
    components: tuple[ProcessedCADComponent, ...]


def working_frame(frame, config):
    if frame.unit == CoordinateUnit.NORMALIZED:
        return frame
    return CoordinateFrame(frame.name, CoordinateUnit.METRE) if config.convert_to_metres else frame


def scale_for(frame, config):
    if frame.unit == CoordinateUnit.NORMALIZED:
        return 1.0
    return METRES_PER_UNIT[frame.unit] if config.convert_to_metres else 1.0


def _neighborhoods(points, count):
    # Include the query point, then explicitly remove it even at duplicate locations.
    distances, indices = cKDTree(points).query(points, k=min(count + 1, len(points)))
    return distances, indices


def _canonical_sign(vectors):
    dominant = np.argmax(np.abs(vectors), axis=-1)
    sign = np.take_along_axis(vectors, dominant[..., None], axis=-1)
    return vectors * np.where(sign < 0, -1, 1)


def geometry_features(points, config: PreprocessConfig = PreprocessConfig()) -> GeometryFeatures:
    points = finite_array(points, (None, 3), "feature points")
    if not len(points):
        raise ValueError("cannot compute geometry features for an empty cloud")
    validate_bounds(points)
    minimum, maximum = points.min(axis=0), points.max(axis=0)
    selected = config.features
    result = {}
    if "bounds" in selected:
        result["bounds"] = np.stack((minimum, maximum))
    if "extents" in selected:
        result["extents"] = maximum - minimum
    if any(name in selected for name in ("centroid", "covariance", "pca")):
        # Use a bounded intermediate for large translations.
        anchor = minimum / 2 + maximum / 2
        centroid = (points - anchor).mean(axis=0) + anchor
        if "centroid" in selected:
            result["centroid"] = finite_array(centroid, (3,), "centroid")
        if "covariance" in selected or "pca" in selected:
            with np.errstate(over="ignore", invalid="ignore"):
                centered = (points - centroid) / np.sqrt(max(len(points) - 1, 1))
                covariance = finite_array(centered.T @ centered, (3, 3), "covariance")
            if "covariance" in selected:
                result["covariance"] = covariance
            if "pca" in selected:
                values, vectors = np.linalg.eigh(covariance)
                result["eigenvalues"] = np.maximum(values[::-1], 0)
                result["eigenvectors"] = _canonical_sign(vectors[:, ::-1].T).T

    if config.estimate_density or config.estimate_normals:
        k = min(config.neighbors, len(points) - 1)
        if k > 0:
            distances, indices = _neighborhoods(points, k)
        if config.estimate_density:
            density = np.zeros(len(points))
            if k > 0:
                radius = distances[:, -1]
                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                    estimates = (k / (4 * np.pi / 3)) / radius**3
                density = np.where((radius > 0) & np.isfinite(estimates), estimates, 0)
            result["density"] = density
        if config.estimate_normals:
            normals = np.zeros_like(points)
            valid = np.zeros(len(points), dtype=bool)
            if k >= 2:
                if not np.isfinite(distances).all():
                    raise ValueError("normal neighborhoods exceed the numeric distance range")
                local = points[indices] - points[:, None, :]
                local -= local.mean(axis=1, keepdims=True)
                with np.errstate(over="ignore", invalid="ignore"):
                    covariances = local.transpose(0, 2, 1) @ local
                if not np.isfinite(covariances).all():
                    raise ValueError("normal neighborhood covariance exceeds the numeric range")
                values, vectors = np.linalg.eigh(covariances)
                valid = (values[:, 1] > values[:, 2] * 1e-12) & (
                    values[:, 1] - values[:, 0] > values[:, 2] * 1e-12
                )
                normals[valid] = _canonical_sign(vectors[valid, :, 0])
            result.update(normals=normals, normal_valid=valid)
    return GeometryFeatures(**result)


def preprocess_cloud(observation: UAVObservation, config: PreprocessConfig = PreprocessConfig()) -> ProcessedCloud:
    raw = np.asarray(observation.xyz)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "iuf":
        raise ValueError("point coordinates must be an N × 3 real numeric array")
    count = len(raw)
    rgb, intensity = observation.rgb, observation.intensity
    if rgb is not None:
        rgb = finite_array(rgb, (count, 3), "point RGB")
        if np.any((rgb < 0) | (rgb > 255)):
            raise ValueError("point RGB values must be in [0, 255]")
    if intensity is not None:
        intensity = finite_array(intensity, (count,), "point intensity")

    indices = np.flatnonzero(np.isfinite(raw).all(axis=1))
    nonfinite = count - len(indices)
    if not len(indices):
        raise ValueError(f"no valid points remain after removing {nonfinite} nonfinite XYZ row(s)")
    duplicates = outliers = downsampled = 0
    if config.remove_duplicates:
        _, first = np.unique(raw[indices], axis=0, return_index=True)
        duplicates = len(indices) - len(first)
        indices = indices[np.sort(first)]

    frame = working_frame(observation.frame, config)
    model = CoordinateFrame(f"{frame.name}/model", frame.unit)
    pose = np.eye(4)
    pose[:3, 3] = -np.asarray(config.model_origin)
    mapping = CoordinateMapping(
        observation.frame, RigidTransform(frame, model, pose), scale_for(observation.frame, config)
    )
    points = mapping.to_model(raw[indices])
    validate_bounds(points)
    if config.outlier_std_ratio is not None and len(points) > 2:
        k = min(config.neighbors, len(points) - 1)
        distances, _ = _neighborhoods(points, k)
        means = distances[:, 1:].mean(axis=1)
        cutoff = means.mean() + config.outlier_std_ratio * means.std()
        if not np.isfinite(cutoff):
            raise ValueError("outlier neighborhood distances exceed the numeric range")
        keep = means <= cutoff
        outliers = int(np.count_nonzero(~keep))
        points, indices = points[keep], indices[keep]
    if config.downsample_size is not None:
        grid = grid_coordinates(points, config.downsample_size, 0)
        order = np.arange(len(points))
        if config.seed is not None:
            order = np.random.default_rng(config.seed).permutation(order)
        _, first = np.unique(grid[order], axis=0, return_index=True)
        selected = np.sort(order[first])
        downsampled = len(points) - len(selected)
        points, indices = points[selected], indices[selected]

    reverse = np.full(count, -1, dtype=np.int64)
    reverse[indices] = np.arange(len(indices))
    return ProcessedCloud(
        points, None if rgb is None else rgb[indices], None if intensity is None else intensity[indices],
        indices, reverse, mapping, geometry_features(points, config),
        CleaningReport(count, nonfinite, duplicates, outliers, downsampled),
    )


def preprocess_cad(design: CADDesign, config: PreprocessConfig = PreprocessConfig()) -> ProcessedCAD:
    scale = scale_for(design.frame, config)
    components = []
    for component in design.components:
        points = component.mesh.vertices
        if component.local_to_cad is not None:
            pose = component.local_to_cad
            points = points @ pose[:3, :3].T + pose[:3, 3]
        points = np.asarray(points) * scale
        components.append(ProcessedCADComponent(component.component_id, points, geometry_features(points, config)))
    return ProcessedCAD(design.frame, working_frame(design.frame, config), scale, tuple(components))
