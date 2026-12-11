"""DataLoader collation for Phase 1 inference records."""
from dataclasses import dataclass

from yolo_pro3d.voxelization import SparseBatch, collate_sparse


@dataclass(frozen=True)
class InferenceBatch:
    voxels: SparseBatch
    cad_context: tuple
    cloud_context: tuple
    cad_geometry: tuple
    sample_ids: tuple


def collate_inference(samples):
    """Collate inference-only inputs without carrying annotations or poses."""
    samples = tuple(samples)
    if not samples:
        raise ValueError("cannot collate an empty inference batch")
    return InferenceBatch(collate_sparse([sample.voxels for sample in samples]),
                          tuple(sample.cad for sample in samples),
                          tuple(sample.cloud for sample in samples),
                          tuple(sample.alignment.components for sample in samples),
                          tuple(sample.sample_id for sample in samples))
