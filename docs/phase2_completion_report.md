# Phase 2 dependency-based completion report

**PHASE 2 COMPLETE — READY FOR PHASE 3**

The six functional dependency gates below pass with the specified noncritical deferrals. This is a revised functional acceptance decision. The original exhaustive Phase 2 acceptance criteria remain incomplete, including additional architecture options, exhaustive test permutations and detailed profiling. The original Phase 1 exhaustive acceptance criteria also remain incomplete. The dependency decisions and later gates are tracked in `deferred_requirements.md`.

## Gate A — Dataset and voxel encoder

**PASS WITH NONCRITICAL DEFERRED REQUIREMENTS.** Phase 1 voxelization supplies named count, XYZ offset, optional RGB and intensity, availability flags and optional density features. The VFE verifies feature order and dimension and runs for one or multiple voxels with LayerNorm and finite gradients. Phase 1 tests cover frames, metre conversion, point/voxel mappings, detection box transformations, segmentation and missing labels. The inference path accepts missing supervision. Evidence is in `tests/test_phase1.py` and `tests/test_phase2_cpu.py`. Additional Phase 1 malformed-input permutations are deferred to real-data integration.

## Gate B — Sparse blocks and hierarchy

**PASS WITH NONCRITICAL DEFERRED REQUIREMENTS.** CUDA tests exercise submanifold coordinate preservation, residual projection, CSP, strided downsampling, odd non-cubic shapes, batch isolation and finite gradients. F0–F3 retain stride, shape, channels, grid origins, signed offsets and frames. `FeatureLevel.metric_centers()` maps rows to nominal model-frame metre anchors, and `effective_spacing` records stride-scaled voxel sizes. The current 3×3 kernel, padding 1 and dilation 1 give nominal input anchor `2q` for stride-2 output index q. Code lives in `models/sparse_backbone.py` and `models/feature_interface.py`. Additional kernels, normalization methods and activation variants are deferred.

## Gate C — Sparse fusion

**PASS WITH NONCRITICAL DEFERRED REQUIREMENTS.** CPU numerical tests check shuffled full BZYX keys, zero-filled partial overlap, duplicate parent queries, cross-batch separation, addition, concatenation and gradients. GPU tests compare batched and isolated outputs at all backbone and neck levels and exercise all three neck modes. FPN maps target indices to parent indices by floor division and uses the target grid. PAN aligns sparse downsampled features to the lateral target. No dense 3D conversion is used. The supported upsampling is target-grid lookup, so inverse-convolution mappings are not used. Alternative fusion strategies are omitted unless a future architecture needs them.

## Gate D — Shared feature interface

**PASS.** `FeatureLevel` provides coordinates, channels, shape, cumulative stride, per-sample grid/frame and metric anchors. `FeatureOutput.point_features()` maps original points to F0 by coordinate lookup and returns a validity mask for retained and matched points. Tests cover reordered coordinates, removed invalid and duplicate points, absent F0 entries, multiple samples, negative signed indices and metric anchor calculations. `InferenceBatch` exposes CAD context, CAD component/prism geometry and point mappings without annotations or poses. Labels, original meshes, initial metadata poses and their validity remain separately available in `PreparedSample`. The downstream contract is in `phase3_interface.md`.

## Gate E — Integration and trainability

**PASS.** GPU tests use the actual synthetic dataset, including a labeled and unlabeled sample. A separate test removes all supervision and an added ground-truth transform before preprocessing, then compares coordinate-aligned F0–F3 and P1–P3 features. Representative tests cover two samples with different active counts, odd non-cubic shapes, feature-to-point retrieval and CAD component context. For residual and CSP configurations in all three neck modes, tests check finite forward/backward values, gradients on all trainable parameters, updates in VFE, backbone and enabled neck groups, and state-dictionary loading into a fresh model with matching outputs. This synthetic loss establishes trainability only.

## Gate F — Local and remote validation

**PASS WITH NONCRITICAL DEFERRED REQUIREMENTS.** Local Python 3.11.14, PyTorch 2.2.2+cu121, NumPy 1.26.4, SciPy 1.13.0, Trimesh 4.9.0 and PyYAML 6.0.1 ran `python -m unittest discover -s tests -q`. There were 51 collected, 47 passed, 0 failed and 4 skipped. All four skips require an explicitly selected CUDA device.

hydro1 Python 3.10.18, PyTorch 2.3.1+cu121, PyTorch CUDA runtime 12.1, spconv 2.3.6, NumPy 1.26.4, SciPy 1.15.3 and Trimesh 4.9.0 ran the same suite with `CUDA_VISIBLE_DEVICES=GPU-3d2f2676-1b1f-78e6-bbbd-e5c913375791 YOLO_PHASE2_TEST_DEVICE=cuda:0`. There were 51 collected, 51 passed, 0 failed and 0 skipped. The selected NVIDIA RTX 6000 Ada has PCI bus ID `00000000:41:00.0`. Selecting the GPU by UUID avoids assuming that PyTorch and `nvidia-smi` indices agree.

A dataset-driven validation report is stored remotely at `/tmp/yolo-phase2-validation-final.json`. The original Phase 1 regression suite is included in both runs. Complete per-module profiling and exhaustive configuration testing are deferred.

## Representative profile

On the RTX 6000 Ada selected by the UUID above, a uniform synthetic cloud of 10,000 points in a 4 m cube with 0.1 m voxels produced 9,249 occupied voxels. The FP32 residual/FPN-PAN model had 11,559,168 parameters. For one warm-up and three timed iterations, mean CUDA-event forward time was 18.78 ms and a single backward measurement was 363.49 ms. Peak allocated memory was 175,634,432 bytes and peak reserved memory was 201,326,592 bytes. Forward timing includes CPU-to-GPU input transfer and sparse input validation. These are preliminary measurements on a shared server and are not accuracy or comparative performance claims. The remote JSON is `/tmp/yolo-phase2-gates-10000-20261125/profile_results.json`. The prior 18.34 ms Ada measurement remains recorded in that earlier profile at `/tmp/yolo-phase2-profile-ada-10000-20261125/profile_results.json`.

## Repository status

The original Phase 1 report remains available as `phase1_completion_report.md`. Source, configuration, tests and documentation remain untracked and were not staged, committed or pushed. No packages or system environments were modified. Major new files include `models/feature_interface.py`, `docs/phase3_interface.md` and `docs/deferred_requirements.md`; existing model, collation, coordinate, test and documentation files were extended.
