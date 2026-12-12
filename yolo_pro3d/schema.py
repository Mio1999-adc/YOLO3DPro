"""Typed records for CAD designs and UAV observations in their native frames."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from trimesh import Trimesh

from .geometry import finite_array, validate_matrix


class CoordinateUnit(str, Enum):
    NORMALIZED = "normalized"
    METRE = "m"
    CENTIMETRE = "cm"
    MILLIMETRE = "mm"
    FOOT = "ft"
    INCH = "in"


@dataclass(frozen=True)
class CoordinateFrame:
    name: str
    unit: CoordinateUnit

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("coordinate frame name must be a nonempty string")
        if not isinstance(self.unit, CoordinateUnit):
            units = ", ".join(unit.value for unit in CoordinateUnit)
            raise ValueError(f"coordinate frame unit must be a CoordinateUnit ({units})")


@dataclass(frozen=True)
class RigidTransform:
    """Map homogeneous column vectors from source to target."""

    source: CoordinateFrame
    target: CoordinateFrame
    matrix: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.source.unit != self.target.unit:
            raise ValueError("rigid transform requires matching units")
        matrix = validate_matrix(self.matrix, rigid=True).copy()
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)

    def apply(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        points = finite_array(points, (None, 3), "transform points")
        with np.errstate(over="ignore", invalid="ignore"):
            result = points @ self.matrix[:3, :3].T + self.matrix[:3, 3]
        return finite_array(result, (None, 3), "transformed points")

    def inverse(self) -> RigidTransform:
        matrix = np.eye(4)
        matrix[:3, :3] = self.matrix[:3, :3].T
        matrix[:3, 3] = -matrix[:3, :3] @ self.matrix[:3, 3]
        return RigidTransform(self.target, self.source, matrix)

    def then(self, following: RigidTransform) -> RigidTransform:
        """Compose this source-to-target transform with a following transform."""
        if self.target != following.source:
            raise ValueError("transform composition requires matching intermediate frames")
        return RigidTransform(self.source, following.target, following.matrix @ self.matrix)


@dataclass(frozen=True)
class CADComponent:
    component_id: str
    geometry_id: str
    mesh: Trimesh
    # Scene node to CAD frame, including any scale in the source asset.
    local_to_cad: NDArray[np.float64] | None
    scene_hierarchy: tuple[str, ...] = ()


@dataclass(frozen=True)
class CADDesign:
    path: Path
    frame: CoordinateFrame
    components: tuple[CADComponent, ...]


@dataclass(frozen=True)
class UAVObservation:
    path: Path
    frame: CoordinateFrame
    xyz: NDArray[np.float64]
    rgb: NDArray[np.float64] | None = None
    intensity: NDArray[np.float64] | None = None

    @property
    def bounds(self) -> NDArray[np.float64]:
        return np.stack((self.xyz.min(axis=0), self.xyz.max(axis=0)))


@dataclass(frozen=True)
class Detection3D:
    """Box in XYZ order. Orientation maps box-local axes into its frame."""

    class_name: str | None
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    component_id: str | None = None
    class_id: int | None = None
    orientation: NDArray[np.float64] | None = None
    frame: CoordinateFrame | None = None
    object_id: str | None = None
    visibility: float | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class Segmentation3D:
    """One semantic class ID per input UAV point in file order."""

    class_ids: NDArray[np.int64]
    instance_ids: NDArray[np.int64] | None = None


@dataclass(frozen=True)
class ComponentProgress:
    component_id: str
    fraction: float | None
    timestamp: str | None = None
    category: str | None = None

    @property
    def missing(self) -> bool:
        return self.fraction is None


@dataclass(frozen=True)
class PairedSample:
    sample_id: str
    cad: CADDesign
    uav: UAVObservation
    uav_to_cad: RigidTransform | None = None
    detections: tuple[Detection3D, ...] | None = None
    segmentation: Segmentation3D | None = None
    progress: tuple[ComponentProgress, ...] | None = None
    detection_complete: bool = True
