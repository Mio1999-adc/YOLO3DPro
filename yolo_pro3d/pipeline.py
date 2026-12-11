"""Assemble a prepared sample from the existing paired dataset records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .annotations import AnnotationConfig, TrainingTargets, prepare_targets
from .alignment import AlignmentPreparation, InitialPose, prepare_alignment
from .geometry import grid_coordinates
from .preprocessing import (
    PreprocessConfig, ProcessedCAD, ProcessedCloud, preprocess_cad, preprocess_cloud,
)
from .schema import PairedSample, RigidTransform
from .voxelization import VoxelConfig, VoxelizedCloud, voxelize
from .voxelization import validate_sparse

import numpy as np


@dataclass(frozen=True)
class DatasetConfig:
    preprocessing: PreprocessConfig = PreprocessConfig()
    voxelization: VoxelConfig = VoxelConfig()
    annotations: AnnotationConfig = AnnotationConfig()


@dataclass(frozen=True)
class PreparedSample:
    original: PairedSample
    cad: ProcessedCAD
    cloud: ProcessedCloud
    voxels: VoxelizedCloud
    targets: TrainingTargets
    model_to_cad: RigidTransform | None
    alignment: AlignmentPreparation

    def inference_inputs(self) -> InferenceInputs:
        return InferenceInputs(self.cad, self.cloud, self.voxels, self.alignment, self.original.sample_id)


@dataclass(frozen=True)
class InferenceInputs:
    """Geometry inputs without supervision or evaluation records."""

    cad: ProcessedCAD
    cloud: ProcessedCloud
    voxels: VoxelizedCloud
    alignment: AlignmentPreparation
    sample_id: str | None = None


def read_dataset_config(path: str | Path) -> DatasetConfig:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        allowed = {"preprocessing", "voxelization", "annotations"}
        if not isinstance(data, dict) or data.keys() - allowed:
            raise ValueError("expected preprocessing, voxelization and/or annotations mappings")
        return DatasetConfig(
            PreprocessConfig(**data.get("preprocessing", {})),
            VoxelConfig(**data.get("voxelization", {})),
            AnnotationConfig(**data.get("annotations", {})),
        )
    except (OSError, yaml.YAMLError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid dataset configuration: {exc}") from exc


def prepare_sample(sample: PairedSample, config: DatasetConfig = DatasetConfig()) -> PreparedSample:
    cad = preprocess_cad(sample.cad, config.preprocessing)
    cloud = preprocess_cloud(sample.uav, config.preprocessing)
    voxels = voxelize(
        cloud.xyz, config.voxelization, rgb=cloud.rgb, intensity=cloud.intensity,
        frame=cloud.coordinates.model,
    )
    targets = prepare_targets(sample, cloud, voxels, config.annotations)
    model_to_cad = None
    if sample.uav_to_cad is not None:
        native_pose = sample.uav_to_cad.matrix.copy()
        native_pose[:3, 3] *= cloud.coordinates.unit_scale
        model_to_cad = RigidTransform(
            cloud.coordinates.model, cad.working_frame,
            native_pose @ cloud.coordinates.working_to_model.inverse().matrix,
        )
    pose = InitialPose(model_to_cad, "metadata") if model_to_cad else InitialPose(None, "unknown")
    alignment = prepare_alignment(sample.cad, cad, cloud, pose)
    return PreparedSample(sample, cad, cloud, voxels, targets, model_to_cad, alignment)


def validate_prepared(sample: PreparedSample) -> None:
    """Validate mappings and frame consistency across preparation stages."""
    cloud, voxels, targets, alignment = sample.cloud, sample.voxels, sample.targets, sample.alignment
    validate_sparse(voxels)
    if len(voxels.point_to_voxel) != len(cloud.xyz):
        raise ValueError("point-to-voxel mapping must have one entry per processed point")
    signed = grid_coordinates(cloud.xyz, voxels.grid.size, voxels.grid.origin)
    expected = signed - voxels.grid.index_offset_xyz
    if not np.array_equal(expected[:, ::-1], voxels.coordinates[voxels.point_to_voxel, 1:]):
        raise ValueError("point-to-voxel mapping does not match voxel coordinates")
    if voxels.grid.frame != cloud.coordinates.model or targets.model_frame != cloud.coordinates.model:
        raise ValueError("voxel and target frames must match the observation model frame")
    segmentation = targets.segmentation
    for label in (segmentation.point_semantic, segmentation.point_instance):
        if label.shape != (len(cloud.xyz),):
            raise ValueError("point label count must match processed points")
    for label in (segmentation.voxel_semantic, segmentation.voxel_instance):
        if label.shape != (len(voxels.coordinates),):
            raise ValueError("voxel label count must match occupied voxels")
    if len(targets.progress_valid) != len(sample.cad.components):
        raise ValueError("progress mask must have one entry per CAD component")
    if len(alignment.components) != len(sample.cad.components):
        raise ValueError("alignment geometry must preserve every CAD component")
    if any(component.prism.frame != sample.cad.working_frame for component in alignment.components):
        raise ValueError("CAD prisms must use the CAD working frame")
