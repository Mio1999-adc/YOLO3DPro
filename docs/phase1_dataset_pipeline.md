# Phase 1 dataset pipeline

The dataset interface reads a JSON or YAML manifest with `read_manifest`, then passes each `PairedSample` to `prepare_sample`. A prepared sample contains CAD component geometry, the cleaned observation, sparse voxels, training targets, and alignment preparation. `collate_sparse` batches voxelized samples.

## Coordinates and units

CAD and UAV frames remain separate. With `convert_to_metres`, each frame is scaled to metres, retaining the original frame and scale in the output. `model_origin` shifts the observation into a model frame and is invertible through `CoordinateMapping`. CAD vertices are transformed from component space into the CAD scene frame using the scene graph matrix before conversion. Existing `uav_to_cad` metadata maps scan column vectors into CAD coordinates. An absent transform is unknown. A metadata pose is an initialization, not evidence of alignment. The construction fixture stores its known synthetic ground truth separately in `state.json`.

Rigid transforms have homogeneous last row [0, 0, 0, 1], orthonormal rotation, and determinant +1 within 1e-6. Their inverse and composition preserve source and target frame metadata. Boxes are represented by center, size, and rotation mapping box-local axes into the stated frame.

## Filtering and labels

Invalid XYZ rows, duplicates, statistical outliers, and downsampling removals are counted separately. `retained_indices` maps processed points to original rows. `original_to_filtered` uses -1 for removed points. RGB and intensity follow retained points. Normals for degenerate neighborhoods are marked invalid. PCA orientations are ambiguous for repeated eigenvalues.

Segmentation uses -1 or null for missing input labels, converted to the configured negative ignore label. Voxel semantic labels use majority voting with smallest-class or ignore-on-tie policies. Instance voting considers points in the winning semantic class. CAD component progress is independent of visible fraction and missing values are masked. Detection class names need an explicit class-ID mapping to be valid training targets.

## Sparse features

For point p, origin o, and scalar voxel size v, the signed XYZ cell is floor((p-o)/v). Negative signed cells are shifted to nonnegative indices by a per-sample offset. Sparse coordinates are int32 [batch, z, y, x], and spatial shape is ZYX. Grid metadata records the original origin, voxel size, and offset for center reconstruction.

The float32 features are point count, mean XYZ offsets from the voxel center, mean RGB, mean intensity, RGB availability, and intensity availability. Optional point density adds an eleventh feature. Missing RGB and intensity have zero values with availability flags set to zero. `validate_sparse` verifies coordinates, dimensions, and mapping/group consistency.

## Alignment preparation

Each component has a PCA-oriented rectangular prism, geometry in the CAD working frame, the original component-to-scene transform, surface area, optional watertight volume, and reproducibly sampled surface points. A prism stores center, dimensions, orthonormal rotation, frame, validity and orientation ambiguity. It supports corners, local coordinates, point distance, containment and rigid transforms. PCA prism orientations are not unique for symmetric shapes.

Observation regions retain processed point indices. Candidate generation records simple dimension similarity and optional semantic mismatch. Candidates are hypotheses only. An explicit frame-compatible pose is required for diagnostics. Chamfer and residual distances are unsquared Euclidean distances. Coverage is computed independently in each direction. Diagnostics do not imply construction progress.

## Synthetic fixture

Run `python scripts/generate_synthetic_dataset.py` to reproduce `tests/fixtures/construction`. It has two observations, four component identities, multiple classes, explicit progress, partial visibility, and an occluded completed component. Construction state and visibility are stored independently. `state.json` is evaluation-only and is not loaded by the inference pipeline. This simple fixture is a minimal numerical test and does not model realistic acquisition noise or construction geometry.

## Current limitations

PCA prisms are approximate and can be degenerate. CAD scene node ancestry and the component-to-scene transform are preserved. Candidate matching provides dimension and aspect scores, semantic filtering, and optional common-frame proximity filtering. Region index groups or processed-point instance IDs must be passed explicitly. The default inference path never derives regions from ground-truth instance labels. The JSON validator checks the produced pipeline and reports the first fatal error, and does not yet implement all requested diagnostic and integrity checks. Expanded synthetic annotation and negative cases, training versus inference interfaces, and coverage of the full P1.6/P1.7 specification remain to be completed. There is no learned or iterative registration implementation.

The Phase 2 consumer should preserve each sample's grid metadata and coordinate frames, use the validity masks, and treat candidate correspondence and initial poses as hypotheses.
