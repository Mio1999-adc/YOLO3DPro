# Phase 3 data and feature interface

The Phase 2 model accepts a `SparseBatch` or an `InferenceBatch` from `collate_inference`. Build the latter from `PreparedSample.inference_inputs()`. It carries voxel grids, processed-point mappings, CAD working geometry and CAD component/prism records. Supervision and initial poses remain in the originating `PreparedSample` and are never passed to the backbone automatically.

```python
from torch.utils.data import DataLoader
from yolo_pro3d.manifest import read_manifest
from yolo_pro3d.pipeline import prepare_sample
from yolo_pro3d.models.dataset import collate_inference
from yolo_pro3d.models.sparse_backbone import YOLOPro3DFeatureExtractor

prepared = [prepare_sample(sample) for sample in read_manifest("manifest.json", "dataset_root")]
loader = DataLoader([item.inference_inputs() for item in prepared], batch_size=2,
                    collate_fn=collate_inference)
inputs = next(iter(loader))
model = YOLOPro3DFeatureExtractor(inputs.voxels.feature_names).to("cuda:0")
output = model(inputs)
level = output.backbone_features["F0"]
anchors_xyz = level.metric_centers()
original_points = output.point_features(sample_index=0)
```

`FeatureLevel.tensor.indices` uses `[batch, z, y, x]`, `features` uses `[active, channels]`, `spatial_shape` is ZYX and `stride` is relative to input voxels. `metric_centers()` returns XYZ nominal receptive-field anchors in each sample's model frame, preserving tensor row order. Pair rows with `indices[:, 0]` and `grids[batch].frame`. The method accepts metre or explicitly normalized units and returns coordinates in that declared unit. `effective_spacing` returns voxel-size times stride per sample. For kernel 3, padding 1, dilation 1 and stride 2, the nominal input index of output q is 2q per stage. Input origins and signed-index offsets remain in `grids`.

`point_features()` uses the original point-to-processed and processed-point-to-voxel mappings, matching input coordinates to F0 by full batch-aware coordinates. It returns original-point-order features and a boolean validity mask. Removed, duplicate or downsampled rows and missing F0 coordinates are zero-filled and marked invalid. They must be excluded from losses and metrics.

Detection boxes, class IDs, instance/semantic labels, ignore masks and component progress are in `prepared[i].targets`. Keep this object separate from `InferenceBatch`. Detection validity and segmentation masks must be respected, and boxes and anchor frames must match before target assignment. `output.cad_context` provides working CAD vertices and `output.cad_geometry` provides components and bounding prisms. The original CAD meshes and valid metadata poses remain in `prepared[i].original` and `prepared[i].model_to_cad`. A metadata pose is an initial hypothesis and should only be used when available at inference time. Ground-truth transformations and labels must stay in training/evaluation code.
