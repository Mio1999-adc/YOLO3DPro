# Phase 2 sparse feature extraction

`yolo_pro3d.models.voxel_encoder` projects the Phase 1 voxel features through a configurable linear/LayerNorm/activation encoder. The feature contract records names, order and scales. RGB is divided by 255 and the other features retain their original scale. Phase 1 supplies zero-filled optional attributes and availability flags. Input feature names must match exactly.

`yolo_pro3d.models.sparse_backbone.YOLOPro3DFeatureExtractor` accepts a Phase 1 `SparseBatch` and optional CAD context. Its default encoder produces 32 channels, a submanifold stem produces F0, and three stride-2 sparse stages produce F1, F2 and F3 with 64, 128 and 256 channels. Stage depth defaults to two. Residual and CSP variants are available. LayerNorm supports single active voxels. This is an initial engineering configuration.

Coordinates use int32 `[batch, z, y, x]` and spatial shapes use `[z, y, x]`. Each level carries its spatial shape, cumulative stride and the original per-sample `VoxelGrid`. For the current 3 × 3 × 3 kernel, stride 2 and padding 1, output index `q` has a nominal receptive-field center at input grid index `2q`. In general an active output receives contributions from neighboring occupied input sites. This center is not a unique physical point or a replacement for the original point-to-voxel map. Per-sample origins, index offsets and frames remain in the original grid metadata.

FPN uses the lateral grid as the target. Each target voxel looks up the coarse feature at `floor(target_zyx / 2)` in the same batch. Missing source coordinates contribute zero. This is target-grid nearest-parent propagation, not inverse convolution. PAN uses sparse stride-2 convolution and matches the result to the lateral target grid. Matching uses `torch.unique` on full coordinate rows, including batch IDs, without packed integer hashes or dense 3D tensors. Source rows must be unique and target rows may repeat for parent lookup. Coordinate sorting costs depend on the PyTorch backend and memory scales with the source and target row counts.

`FeatureOutput` exposes backbone and neck `FeatureLevel` objects, the voxel batch and optional CAD context. `original_resolution()` returns F0. Each voxel sample in the batch retains its point-to-voxel mapping. `collate_inference` consumes Phase 1 inference records and carries only voxel data and CAD geometry. The feature encoder does not read detection, segmentation, progress or alignment labels.

The validation CLI uses the actual construction fixture. The profiling CLI generates a uniform synthetic cloud in `[0, 4)` metres. It reports CUDA-event forward times, one backward time, CPU preparation, allocator peaks and approximate tensor bytes. Current CUDA-event forward timing includes input copying and sparse validation. It is not an isolated backbone kernel measurement. See the completion report for missing measurements, limitations and measured results.

Sparse convolutions, residual blocks, CSP and FPN/PAN are established building blocks. This implementation does not establish a novel research contribution or a performance improvement. Future task heads should preserve coordinate frames and sample boundaries, and must not treat metadata initial poses as registration results.

## Dependency-based Phase 3 interface

`FeatureLevel.metric_centers()` returns row-aligned nominal XYZ anchors in each sample's metre model frame and `effective_spacing` records per-sample stride-scaled voxel sizes. `FeatureOutput.point_features(sample_index)` retrieves F0 rows in original point order using coordinate matching and returns an explicit mask. `collate_inference` carries CAD geometry and cloud mappings separately from supervision. `docs/phase3_interface.md` defines the target and frame contract.
