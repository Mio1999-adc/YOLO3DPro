"""Read versioned JSON or YAML manifests and validate paired samples."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .geometry import finite_array, validate_rotation
from .loaders import load_cad, load_uav
from .schema import (
    ComponentProgress,
    CoordinateFrame,
    CoordinateUnit,
    Detection3D,
    PairedSample,
    RigidTransform,
    Segmentation3D,
)


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _list(value, label):
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _frame(record, label):
    name = _text(record.get("frame"), f"{label}.frame")
    unit = record.get("unit")
    try:
        return CoordinateFrame(name, CoordinateUnit(unit))
    except ValueError as exc:
        choices = ", ".join(item.value for item in CoordinateUnit)
        raise ValueError(f"{label}.unit must be one of {choices}; got {unit!r}") from exc


def _component_id(value, component_ids, label):
    component_id = _text(value, label)
    if component_id not in component_ids:
        raise ValueError(f"{label} references unknown CAD component {component_id!r}")
    return component_id


def _fraction(value, label):
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a number in [0, 1]")
    return float(value)


def _detections(value, component_ids, cad_frame, uav_frame):
    detections = []
    for index, entry in enumerate(_list(value, "labels.detections")):
        label = f"labels.detections[{index}]"
        entry = _mapping(entry, label)
        class_name = entry.get("class_name")
        class_id = entry.get("class_id")
        if class_name is not None or class_id is None:
            class_name = _text(class_name, f"{label}.class_name")
        if class_id is not None and (type(class_id) is not int or not 0 <= class_id <= np.iinfo(np.int64).max):
            raise ValueError(f"{label}.class_id must be a nonnegative 64-bit integer")
        center = finite_array(entry.get("center"), (3,), f"{label}.center")
        size = finite_array(entry.get("size"), (3,), f"{label}.size")
        if np.any(size <= 0):
            raise ValueError(f"{label}.size must be strictly positive")
        component_id = entry.get("component_id")
        if component_id is not None:
            component_id = _component_id(component_id, component_ids, f"{label}.component_id")
        orientation = entry.get("orientation")
        if orientation is not None:
            try:
                orientation = validate_rotation(orientation)
            except ValueError as exc:
                raise ValueError(f"{label}.orientation: {exc}") from exc
        frame = entry.get("frame", uav_frame.name)
        if frame == uav_frame.name:
            frame = uav_frame
        elif frame == cad_frame.name:
            frame = cad_frame
        else:
            raise ValueError(f"{label}.frame must name the CAD or UAV frame")
        object_id = entry.get("object_id")
        if object_id is not None:
            object_id = _text(object_id, f"{label}.object_id")
        detections.append(Detection3D(
            class_name, tuple(center), tuple(size), component_id, class_id, orientation, frame,
            object_id, _fraction(entry.get("visibility"), f"{label}.visibility"),
            _fraction(entry.get("confidence"), f"{label}.confidence"),
        ))
    return tuple(detections)


def _point_ids(value, point_count, label):
    ids = _list(value, label)
    if len(ids) != point_count:
        raise ValueError(
            f"{label} has {len(ids)} entries; "
            f"expected one per UAV point ({point_count})"
        )
    limit = np.iinfo(np.int64).max
    if any(item is not None and (type(item) is not int or not -1 <= item <= limit) for item in ids):
        raise ValueError(f"{label} must contain nonnegative 64-bit integers, -1, or null")
    return np.asarray([-1 if item is None else item for item in ids], dtype=np.int64)


def _segmentation(value, point_count):
    entry = _mapping(value, "labels.segmentation")
    classes = _point_ids(entry.get("class_ids"), point_count, "labels.segmentation.class_ids")
    instances = entry.get("instance_ids")
    if instances is not None:
        instances = _point_ids(instances, point_count, "labels.segmentation.instance_ids")
    return Segmentation3D(classes, instances)


def _progress(value, component_ids):
    progress = []
    seen = set()
    for index, entry in enumerate(_list(value, "labels.progress")):
        label = f"labels.progress[{index}]"
        entry = _mapping(entry, label)
        component_id = _component_id(entry.get("component_id"), component_ids, f"{label}.component_id")
        if component_id in seen:
            raise ValueError(f"{label} repeats component {component_id!r}")
        fraction = _fraction(entry.get("fraction"), f"{label}.fraction")
        timestamp, category = entry.get("timestamp"), entry.get("category")
        if timestamp is not None:
            timestamp = _text(timestamp, f"{label}.timestamp")
        if category is not None:
            category = _text(category, f"{label}.category")
        seen.add(component_id)
        progress.append(ComponentProgress(component_id, fraction, timestamp, category))
    return tuple(progress)


def _load_sample(record, sample_id, root, allow_nonfinite_xyz):
    detection_complete = record.get("detection_complete", True)
    if type(detection_complete) is not bool:
        raise ValueError("detection_complete must be boolean")
    cad_record = _mapping(record.get("cad"), "cad")
    uav_record = _mapping(record.get("uav"), "uav")
    cad_frame = _frame(cad_record, "cad")
    uav_frame = _frame(uav_record, "uav")
    cad = load_cad(root / _text(cad_record.get("path"), "cad.path"), cad_frame)
    uav = load_uav(root / _text(uav_record.get("path"), "uav.path"), uav_frame,
                   allow_nonfinite_xyz=allow_nonfinite_xyz)
    matrix = record.get("uav_to_cad")
    transform = None
    if matrix is not None:
        if cad_frame.unit != uav_frame.unit:
            raise ValueError("uav_to_cad requires matching units for a rigid transform")
        try:
            transform = RigidTransform(uav_frame, cad_frame, matrix)
        except ValueError as exc:
            raise ValueError(f"uav_to_cad: {exc}") from exc

    labels = record.get("labels")
    if labels is None:
        return PairedSample(sample_id, cad, uav, transform, detection_complete=detection_complete)
    labels = _mapping(labels, "labels")
    unknown = labels.keys() - {"detections", "segmentation", "progress"}
    if unknown:
        raise ValueError(f"labels contains unsupported fields: {', '.join(sorted(map(str, unknown)))}")
    component_ids = {component.component_id for component in cad.components}
    detections = labels.get("detections")
    segmentation = labels.get("segmentation")
    progress = labels.get("progress")
    return PairedSample(
        sample_id=sample_id,
        cad=cad,
        uav=uav,
        uav_to_cad=transform,
        detections=_detections(detections, component_ids, cad_frame, uav_frame) if detections is not None else None,
        segmentation=_segmentation(segmentation, len(uav.xyz)) if segmentation is not None else None,
        progress=_progress(progress, component_ids) if progress is not None else None,
        detection_complete=detection_complete,
    )


def read_manifest(
    path: str | Path, dataset_root: str | Path | None = None, *, allow_nonfinite_xyz=False
) -> Iterator[PairedSample]:
    """Yield validated samples individually, retaining only the current pair."""
    path = Path(path)
    root = path.parent if dataset_root is None else Path(dataset_root)
    try:
        suffix = path.suffix.lower()
        if suffix not in {".json", ".yaml", ".yml"}:
            raise ValueError("unsupported manifest format; expected .json, .yaml, or .yml")
        with path.open(encoding="utf-8") as stream:
            if suffix == ".json":
                document = json.load(stream)
            else:
                try:
                    import yaml
                except ImportError as exc:
                    raise ValueError("YAML manifests require PyYAML; JSON is also supported") from exc
                try:
                    document = yaml.safe_load(stream)
                except yaml.YAMLError as exc:
                    raise ValueError(f"invalid YAML: {exc}") from exc
        document = _mapping(document, "manifest")
        version = document.get("schema_version")
        if type(version) is not int or version != 1:
            raise ValueError("schema_version must be 1")
        samples = _list(document.get("samples"), "samples")
        if not samples:
            raise ValueError("samples must contain at least one paired sample")
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc

    seen = set()
    for index, record in enumerate(samples):
        label = f"samples[{index}]"
        try:
            record = _mapping(record, label)
            sample_id = _text(record.get("id"), f"{label}.id")
            label += f" ({sample_id!r})"
            if sample_id in seen:
                raise ValueError("duplicate sample ID")
            seen.add(sample_id)
            sample = _load_sample(record, sample_id, root, allow_nonfinite_xyz)
        except ValueError as exc:
            raise ValueError(f"{path}: {label}: {exc}") from exc
        yield sample
