"""Geometry for alignment preparation. Distances use unsquared Euclidean units."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from .geometry import finite_array, validate_rotation
from .preprocessing import GeometryFeatures, ProcessedCAD, ProcessedCloud, geometry_features, PreprocessConfig
from .schema import CoordinateFrame, RigidTransform


@dataclass(frozen=True)
class Prism:
    component_id: str
    center: np.ndarray
    dimensions: np.ndarray
    rotation: np.ndarray
    frame: CoordinateFrame
    provenance: str = "pca"
    orientation_ambiguous: bool = False
    valid: bool = True

    def __post_init__(self):
        center = finite_array(self.center, (3,), "prism center")
        dimensions = finite_array(self.dimensions, (3,), "prism dimensions")
        if np.any(dimensions < 0):
            raise ValueError("prism dimensions must be nonnegative")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "dimensions", dimensions)
        object.__setattr__(self, "rotation", validate_rotation(self.rotation))

    @property
    def volume(self):
        return float(np.prod(self.dimensions))

    @property
    def axes(self):
        return self.rotation.copy()

    def local_to_world(self, points):
        return finite_array(points, (None, 3), "local points") @ self.rotation.T + self.center

    def corners(self):
        signs = np.asarray(list(product((-0.5, 0.5), repeat=3)))
        return self.local_to_world(signs * self.dimensions)

    def aabb(self):
        corners = self.corners()
        return np.stack((corners.min(axis=0), corners.max(axis=0)))

    def distance(self, points):
        points = finite_array(points, (None, 3), "query points")
        local = (points - self.center) @ self.rotation
        return np.linalg.norm(np.maximum(np.abs(local) - self.dimensions / 2, 0), axis=1)

    def contains(self, points, tolerance=1e-8):
        return self.distance(points) <= tolerance

    def transformed(self, transform):
        if transform.source != self.frame:
            raise ValueError("prism and transform source frames differ")
        return Prism(self.component_id, transform.apply(self.center[None])[0], self.dimensions,
                     transform.matrix[:3, :3] @ self.rotation, transform.target,
                     self.provenance, self.orientation_ambiguous, self.valid)


def prism_from_points(component_id, points, frame):
    points = finite_array(points, (None, 3), "prism points")
    if not len(points):
        raise ValueError("cannot construct prism from empty geometry")
    features = geometry_features(points)
    values = features.eigenvalues
    rotation = features.eigenvectors.copy()
    if np.linalg.det(rotation) < 0:
        rotation[:, -1] *= -1
    local = points @ rotation
    minimum, maximum = local.min(axis=0), local.max(axis=0)
    dimensions = maximum - minimum
    tolerance = max(float(values[0]), 1e-15) * 1e-6
    ambiguous = bool(np.any(np.abs(np.diff(values)) <= tolerance))
    return Prism(component_id, ((minimum + maximum) / 2) @ rotation.T,
                 dimensions, rotation, frame, orientation_ambiguous=ambiguous,
                 valid=bool(np.all(dimensions > max(float(dimensions.max()) * 1e-6, 1e-12))))


@dataclass(frozen=True)
class InitialPose:
    transform: RigidTransform | None
    provenance: str

    def __post_init__(self):
        if self.provenance not in ("unknown", "identity", "metadata", "user", "estimated", "ground_truth"):
            raise ValueError("invalid transformation provenance")
        if (self.provenance == "unknown") != (self.transform is None):
            raise ValueError("unknown provenance requires an absent transform and vice versa")
        if self.provenance == "identity" and not np.allclose(self.transform.matrix, np.eye(4)):
            raise ValueError("identity initialization requires an identity matrix")


@dataclass(frozen=True)
class ComponentGeometry:
    component_id: str
    vertices: np.ndarray
    faces: np.ndarray
    component_to_scene: np.ndarray | None
    prism: Prism
    centroid: np.ndarray
    surface_area: float
    volume: float | None
    surface_points: np.ndarray
    watertight: bool
    semantic_class: str | None = None
    original_vertices: np.ndarray | None = None
    original_frame: CoordinateFrame | None = None
    scene_hierarchy: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObservationRegion:
    region_id: str
    indices: np.ndarray
    points: np.ndarray
    prism: Prism
    semantic_class: str | None = None
    features: GeometryFeatures | None = None


@dataclass(frozen=True)
class Candidate:
    component_id: str
    region_id: str
    score: float
    dimension_ratio: float
    valid: bool
    rejection_reasons: tuple[str, ...]
    aspect_ratio_similarity: float = 0.0
    centroid_distance: float | None = None


@dataclass(frozen=True)
class AlignmentPreparation:
    components: tuple[ComponentGeometry, ...]
    observation: ProcessedCloud
    regions: tuple[ObservationRegion, ...]
    initial_pose: InitialPose
    candidates: tuple[Candidate, ...]
    warnings: tuple[str, ...]


def _sample_surface(vertices, faces, count, seed):
    triangles = vertices[faces]
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    if not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("cannot sample mesh with invalid surface area")
    rng = np.random.default_rng(seed)
    picked = triangles[rng.choice(len(faces), size=count, p=area / area.sum())]
    uv = rng.random((count, 2))
    root = np.sqrt(uv[:, 0])
    return ((1 - root)[:, None] * picked[:, 0] +
            (root * (1 - uv[:, 1]))[:, None] * picked[:, 1] +
            (root * uv[:, 1])[:, None] * picked[:, 2])


def prepare_alignment(design, cad: ProcessedCAD, observation: ProcessedCloud,
                      initial_pose: InitialPose | None = None, *, sample_count=256,
                      seed=0, regions=None, instance_ids=None, semantic_classes=None,
                      min_dimension_similarity=0.0, min_aspect_similarity=0.0,
                      max_centroid_distance=None):
    if type(sample_count) is not int or sample_count < 1:
        raise ValueError("sample_count must be a positive integer")
    for name, value in (("min_dimension_similarity", min_dimension_similarity),
                        ("min_aspect_similarity", min_aspect_similarity)):
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if max_centroid_distance is not None and (
        not np.isfinite(max_centroid_distance) or max_centroid_distance <= 0
    ):
        raise ValueError("max_centroid_distance must be positive and finite")
    semantic_classes = {} if semantic_classes is None else semantic_classes
    components = []
    warnings = []
    for source, processed in zip(design.components, cad.components):
        vertices = processed.vertices
        faces = np.asarray(source.mesh.faces, dtype=np.int64)
        prism = prism_from_points(source.component_id, vertices, cad.working_frame)
        triangles = vertices[faces]
        area = float(np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                             triangles[:, 2] - triangles[:, 0]), axis=1).sum() / 2)
        watertight = bool(source.mesh.is_watertight)
        # Scene transforms may contain scale, so measure volume in the working frame.
        import trimesh
        world_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        volume = float(world_mesh.volume) if watertight and world_mesh.is_volume else None
        if volume is None:
            warnings.append(f"{source.component_id}: volume unavailable")
        if prism.orientation_ambiguous:
            warnings.append(f"{source.component_id}: prism orientation ambiguous")
        if not prism.valid:
            warnings.append(f"{source.component_id}: degenerate bounding prism")
        components.append(ComponentGeometry(
            source.component_id, vertices, faces, source.local_to_cad, prism,
            vertices.mean(axis=0), area, volume, _sample_surface(vertices, faces, sample_count, seed),
            watertight, semantic_classes.get(source.component_id),
            np.asarray(source.mesh.vertices).copy(),
            CoordinateFrame(f"{design.frame.name}/{source.component_id}", design.frame.unit),
            source.scene_hierarchy,
        ))

    if initial_pose is None:
        initial_pose = InitialPose(None, "unknown")
    if initial_pose.transform is not None and (
        initial_pose.transform.source != observation.coordinates.model
        or initial_pose.transform.target != cad.working_frame
    ):
        raise ValueError("initial transform must map observation model frame to CAD frame")
    if max_centroid_distance is not None and initial_pose.transform is None:
        raise ValueError("spatial candidate filtering requires a common-frame transform")
    if max_centroid_distance is not None and initial_pose.provenance == "ground_truth":
        raise ValueError("ground truth cannot be used to filter inference candidates")
    if instance_ids is not None:
        if regions is not None:
            raise ValueError("provide explicit regions or instance IDs, not both")
        instance_ids = np.asarray(instance_ids)
        if instance_ids.shape != (len(observation.xyz),) or instance_ids.dtype.kind not in "iu":
            raise ValueError("instance IDs must be one integer per processed point")
        regions = [(str(value), np.flatnonzero(instance_ids == value), None)
                   for value in np.unique(instance_ids) if value >= 0]
    if regions is None:
        regions = [("observation", np.arange(len(observation.xyz)), None)]
    prepared_regions = []
    for region_id, indices, semantic in regions:
        indices = np.asarray(indices)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                or np.any(indices < 0) or np.any(indices >= len(observation.xyz))):
            raise ValueError(f"region {region_id!r} has invalid point indices")
        indices = indices.astype(np.int64)
        points = observation.xyz[indices]
        prepared_regions.append(ObservationRegion(
            str(region_id), indices, points,
            prism_from_points(str(region_id), points, observation.coordinates.model), semantic,
            geometry_features(points, PreprocessConfig(estimate_density=True)),
        ))
    candidates = []
    for component in components:
        for region in prepared_regions:
            a, b = np.sort(component.prism.dimensions), np.sort(region.prism.dimensions)
            ratio = float(np.min(np.minimum(a, b) / np.maximum(np.maximum(a, b), 1e-12)))
            a_shape = a / max(float(a[-1]), 1e-12)
            b_shape = b / max(float(b[-1]), 1e-12)
            aspect = float(np.min(np.minimum(a_shape, b_shape) / np.maximum(np.maximum(a_shape, b_shape), 1e-12)))
            reasons = []
            if component.semantic_class is not None and region.semantic_class is not None:
                if component.semantic_class != region.semantic_class:
                    reasons.append("semantic mismatch")
            if ratio < min_dimension_similarity:
                reasons.append("dimension mismatch")
            if aspect < min_aspect_similarity:
                reasons.append("aspect ratio mismatch")
            distance = None
            if max_centroid_distance is not None:
                center = initial_pose.transform.apply(region.prism.center[None, :])[0]
                distance = float(np.linalg.norm(center - component.prism.center))
                if distance > max_centroid_distance:
                    reasons.append("centroid distance exceeds threshold")
            candidates.append(Candidate(component.component_id, region.region_id, ratio, ratio,
                                        not reasons, tuple(reasons), aspect, distance))
    return AlignmentPreparation(tuple(components), observation, tuple(prepared_regions),
                                initial_pose, tuple(candidates), tuple(warnings))


def alignment_diagnostics(cad_points, scan_points, cad_frame, scan_frame, transform, threshold):
    if transform.source != scan_frame or transform.target != cad_frame:
        raise ValueError("transform must map scan frame to CAD frame")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("coverage threshold must be positive and finite")
    cad = finite_array(cad_points, (None, 3), "CAD points")
    scan = transform.apply(scan_points)
    if not len(cad) or not len(scan):
        raise ValueError("alignment diagnostics require nonempty point sets")
    scan_dist = cKDTree(cad).query(scan)[0]
    cad_dist = cKDTree(scan).query(cad)[0]
    cad_min, cad_max = cad.min(axis=0), cad.max(axis=0)
    scan_min, scan_max = scan.min(axis=0), scan.max(axis=0)
    intersection = np.maximum(np.minimum(cad_max, scan_max) - np.maximum(cad_min, scan_min), 0)
    return {
        "scan_to_cad_mean": float(scan_dist.mean()),
        "cad_to_scan_mean": float(cad_dist.mean()),
        "chamfer_mean": float((scan_dist.mean() + cad_dist.mean()) / 2),
        "scan_median": float(np.median(scan_dist)),
        "scan_rmse": float(np.sqrt(np.mean(scan_dist ** 2))),
        "cad_median": float(np.median(cad_dist)),
        "cad_rmse": float(np.sqrt(np.mean(cad_dist ** 2))),
        "scan_coverage": float(np.mean(scan_dist <= threshold)),
        "cad_coverage": float(np.mean(cad_dist <= threshold)),
        "aabb_intersection_volume": float(np.prod(intersection)),
    }
