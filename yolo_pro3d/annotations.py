"""Prepare detection, segmentation and construction-progress supervision."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from .geometry import finite_array, validate_rotation
from .preprocessing import ProcessedCloud
from .schema import CADComponent, ComponentProgress, CoordinateFrame, Detection3D, PairedSample
from .voxelization import VoxelizedCloud


@dataclass(frozen=True)
class AnnotationConfig:
    class_ids: Mapping[str, int] = field(default_factory=dict)
    ignore_label: int = -1
    vote_tie: str = "smallest"

    def __post_init__(self):
        if type(self.ignore_label) is not int or not np.iinfo(np.int64).min <= self.ignore_label < 0:
            raise ValueError("ignore_label must be a negative 64-bit integer")
        if self.vote_tie not in ("smallest", "ignore"):
            raise ValueError("vote_tie must be 'smallest' or 'ignore'")
        if not isinstance(self.class_ids, Mapping) or any(
            not isinstance(name, str) or not name.strip()
            or type(identifier) is not int or not 0 <= identifier <= np.iinfo(np.int64).max
            for name, identifier in self.class_ids.items()
        ):
            raise ValueError("class_ids must map class names to nonnegative 64-bit integers")
        object.__setattr__(self, "class_ids", MappingProxyType(dict(self.class_ids)))


@dataclass(frozen=True)
class SegmentationTargets:
    point_semantic: NDArray[np.int64]
    voxel_semantic: NDArray[np.int64]
    point_instance: NDArray[np.int64]
    voxel_instance: NDArray[np.int64]
    semantic_available: bool
    instance_available: bool
    ignore_label: int

    @property
    def point_semantic_valid(self):
        return self.point_semantic != self.ignore_label

    @property
    def voxel_semantic_valid(self):
        return self.voxel_semantic != self.ignore_label

    @property
    def point_instance_valid(self):
        return self.point_instance != self.ignore_label

    @property
    def voxel_instance_valid(self):
        return self.voxel_instance != self.ignore_label


@dataclass(frozen=True)
class TrainingTargets:
    detections: tuple[Detection3D, ...] | None
    detection_class_ids: NDArray[np.int64]
    detection_valid: NDArray[np.bool_]
    detection_in_model_frame: NDArray[np.bool_]
    segmentation: SegmentationTargets
    progress: tuple[ComponentProgress | None, ...]
    progress_valid: NDArray[np.bool_]
    cad_components: tuple[CADComponent, ...]
    model_frame: CoordinateFrame
    detection_complete: bool = True


def _prepare_box(box, sample, cloud, config):
    center = finite_array(box.center, (3,), "box center")
    size = finite_array(box.size, (3,), "box dimensions")
    if np.any(size <= 0):
        raise ValueError("box dimensions must be strictly positive")
    orientation = np.eye(3) if box.orientation is None else validate_rotation(box.orientation)
    identifier = box.class_id
    assigned_id = config.class_ids.get(box.class_name)
    if identifier is None:
        identifier = assigned_id
    elif type(identifier) is not int or not 0 <= identifier <= np.iinfo(np.int64).max:
        raise ValueError("detection class ID must be a nonnegative 64-bit integer")
    elif assigned_id is not None and assigned_id != identifier:
        raise ValueError(f"detection class ID conflicts with class_ids for {box.class_name!r}")
    for name in ("visibility", "confidence"):
        value = getattr(box, name)
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
            raise ValueError(f"detection {name} must be a number in [0, 1]")

    frame = box.frame or sample.uav.frame
    if frame is sample.uav.frame or (frame == sample.uav.frame and frame is not sample.cad.frame):
        pass
    elif frame == sample.cad.frame:
        if sample.uav_to_cad is None:
            return replace(box, class_id=identifier, frame=frame), False
        inverse = sample.uav_to_cad.inverse()
        center = inverse.apply(center[None, :])[0]
        orientation = inverse.matrix[:3, :3] @ orientation
    else:
        raise ValueError(f"detection frame {frame.name!r} must match the UAV or CAD frame")

    mapping = cloud.coordinates
    center = mapping.to_model(center[None, :])[0]
    orientation = mapping.working_to_model.matrix[:3, :3] @ orientation
    size = finite_array(size * mapping.unit_scale, (3,), "transformed box dimensions")
    if np.any(size <= 0):
        raise ValueError("transformed box dimensions fell outside the numeric range")
    return replace(
        box, center=tuple(center), size=tuple(size), orientation=orientation,
        class_id=identifier, frame=mapping.model,
    ), True


def _map_point_labels(values, cloud, ignore, label):
    if values is None:
        return np.full(len(cloud.xyz), ignore, dtype=np.int64)
    values = np.asarray(values)
    if (
        values.shape != (cloud.report.original_count,) or values.dtype.kind not in "iu"
        or np.any(values > np.iinfo(np.int64).max)
        or (values.dtype.kind == "i" and np.any((values < -1) & (values != ignore)))
    ):
        raise ValueError(f"{label} requires one valid integer label per original point")
    retained = values[cloud.retained_indices].astype(np.int64)
    retained[retained < 0] = ignore
    return retained


def _vote(labels, assignment, voxel_count, config, eligible):
    output = np.full(voxel_count, config.ignore_label, dtype=np.int64)
    keep = (labels != config.ignore_label) & eligible
    pairs, counts = np.unique(
        np.column_stack((assignment[keep], labels[keep])), axis=0, return_counts=True
    )
    if not len(pairs):
        return output
    voxels, ids = pairs.T
    ranking = np.lexsort((ids, -counts, voxels))
    sorted_voxels = voxels[ranking]
    first = ranking[np.r_[True, sorted_voxels[1:] != sorted_voxels[:-1]]]
    output[voxels[first]] = ids[first]
    if config.vote_tie == "ignore":
        tied = (sorted_voxels[1:] == sorted_voxels[:-1]) & (counts[ranking[1:]] == counts[ranking[:-1]])
        runners_up = ranking[1:][tied]
        winners = np.zeros(voxel_count, dtype=np.int64)
        winners[voxels[first]] = counts[first]
        contested = counts[runners_up] == winners[voxels[runners_up]]
        output[voxels[runners_up][contested]] = config.ignore_label
    return output


def _segmentation_targets(segmentation, cloud, voxels, config):
    semantic = None if segmentation is None else segmentation.class_ids
    instance = None if segmentation is None else segmentation.instance_ids
    ignore = config.ignore_label
    point_semantic = _map_point_labels(semantic, cloud, ignore, "semantic segmentation")
    point_instance = _map_point_labels(instance, cloud, ignore, "instance segmentation")
    assignment, count = voxels.point_to_voxel, len(voxels.features)
    labeled = point_semantic != ignore
    voxel_semantic = _vote(point_semantic, assignment, count, config, labeled)
    same_class = labeled & (point_semantic == voxel_semantic[assignment])
    # Preserve original instance labels on retained points, but vote only among
    # points belonging to the winning semantic class for each voxel.
    voxel_instance = _vote(point_instance, assignment, count, config, same_class)
    return SegmentationTargets(
        point_semantic, voxel_semantic, point_instance, voxel_instance,
        semantic is not None, instance is not None, ignore,
    )


def prepare_targets(
    sample: PairedSample, cloud: ProcessedCloud, voxels: VoxelizedCloud,
    config: AnnotationConfig = AnnotationConfig(),
) -> TrainingTargets:
    components = sample.cad.components
    component_ids = {component.component_id for component in components}
    boxes, model_frame = [], []
    for box in sample.detections or ():
        if box.component_id is not None and box.component_id not in component_ids:
            raise ValueError(f"detection references unknown CAD component {box.component_id!r}")
        transformed, consistent = _prepare_box(box, sample, cloud, config)
        boxes.append(transformed)
        model_frame.append(consistent)
    ids = np.asarray(
        [box.class_id if box.class_id is not None else config.ignore_label for box in boxes],
        dtype=np.int64,
    )
    model_frame = np.asarray(model_frame, dtype=bool)

    progress_by_id = {}
    for entry in sample.progress or ():
        if entry.component_id not in component_ids or entry.component_id in progress_by_id:
            raise ValueError(f"invalid or repeated progress component {entry.component_id!r}")
        value = entry.fraction
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
            raise ValueError(f"progress for {entry.component_id!r} must be in [0, 1]")
        progress_by_id[entry.component_id] = entry
    progress = tuple(progress_by_id.get(component.component_id) for component in components)
    return TrainingTargets(
        None if sample.detections is None else tuple(boxes),
        ids, (ids != config.ignore_label) & model_frame, model_frame,
        _segmentation_targets(sample.segmentation, cloud, voxels, config), progress,
        np.asarray([entry is not None and not entry.missing for entry in progress], dtype=bool),
        components, cloud.coordinates.model, sample.detection_complete,
    )
