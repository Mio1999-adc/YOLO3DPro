# Phase 6 status

PHASE 6 INCOMPLETE — CRITICAL SD-DPM BLOCKERS REMAIN.

EXPERIMENTAL INFRASTRUCTURE INCOMPLETE — CORE WORKLOAD OR EVALUATION BLOCKERS REMAIN.

The current branch calculates neighborhood descriptors, assigns points to reference surfaces using configurable geometric terms, reports surface coverage, validates mesh volume, and computes conservative volume bounds. It preserves controlled versus autonomous provenance. A controlled held-out scene returned `COVERAGE_ONLY` with 96 matched points across three visible components and an unknown fourth component. All component volume completions remained unknown, so the global lower and upper bounds were 0 and 1. The learned-perception autonomous scene returned `INVALID_ALIGNMENT`. The controlled result does not establish progress-estimation accuracy.

The local CPU profiler measured one cold invocation of the 96-point, four-component controlled case in approximately 0.149 seconds, with process peak RSS of 616188 KiB. The hydro1 CPU invocation measured approximately 0.135 seconds and 69808 KiB peak RSS. These measurements include one process-level high-water mark and are not scaling benchmarks.

Local regression ran 96 tests with 88 passing and eight CUDA tests skipped. The hydro1 regression passed 96 tests on the RTX 6000 Ada selected by UUID. Focused tests include neighborhoods, duplicate coordinates, mesh volume, unknown-component bounds, controlled interchange and provenance, exact synthetic OBB/ICP registration, and dual-branch unknown handling.

## Outstanding mandatory work

- A valid mapping from observable geometry to component volume completion, with partial construction and occlusion tests, is missing. Current surface coverage is deliberately not reported as volume completion.
- Matching, confidence, semantically constrained associations, descriptor ablations and ambiguity require substantially broader validation. Current descriptor weights are uncalibrated and manuscript equations were unavailable locally.
- The complete building-level construction workload, unified evaluator and experimental workload families remain incomplete. The existing Phase 5 generator handles individual synthetic components, and now accepts configurable construction stages.
- The PCA-OBB/ICP baseline performs a basic exact synthetic rigid registration and surface voxel coverage, but its broader partial-overlap and progress-estimation gates remain unverified.
- Official GeoTransformer and PTv3 implementations were identified but not installed, integrated or run. They are not operational baselines.
- BuildingNet access requires a request. No release files were acquired. A candidate BIMNet release was identified, but the intended manuscript dataset is not confirmed and no BIMNet files were acquired or adapted.
- Reference caching is in-memory only. No comprehensive benchmark, dataset adapters, full-scale profiling, or paired controlled/autonomous workload evaluation has been completed.

Phase 4 autonomous alignment and Phase 5 validation remain incomplete. See `dataset_acquisition.md` for source links and release-access status. `scripts/validate_sddpm.py` intentionally returns nonzero while mandatory gates remain open.

# Phase 6 completion follow-up

## Current readiness

- PHASE 6 CORE PARTIALLY READY — LIMITED COMPONENT SUPPORT OR VALIDATION REMAINS.
- EXPERIMENTAL INFRASTRUCTURE INCOMPLETE — CORE WORKLOAD OR EVALUATION BLOCKERS REMAIN.
- JUPYTER ENVIRONMENT PARTIALLY READY — ACCESS OR NOTEBOOK BLOCKERS REMAIN.
- NOT READY FOR PHASE 7 — CRITICAL CORE DEPENDENCIES REMAIN.

A constant-cross-section linear-growth estimator now accepts an explicitly supplied construction direction and a declared visible frontier. It uses matched point extent in the common frame. Its estimate and bounds depend on those assumptions. If the frontier is not declared visible, it returns a lower bound and an unknown upper region. Unknown components remain in the global denominator. Bounds are conditional engineering assumptions and are not calibrated intervals. The previously held-out four-component scene continues to return broad uncertainty without privileged construction assumptions.

A deterministic box-column test at 10%, 25%, 50%, 75%, 90% and 100% produced component estimates within 0.05 of true fraction when the frontier was declared visible. Empty point sets remained unknown. This tests a restricted, informative geometry and does not establish general visibility robustness.

A building prototype generated three independent two-floor buildings, one per split, each with 16 components and seven stages. Progress labels use summed component volume, including overlapping component quantities. The test-building pilot assumed all frontiers visible and used 64 points per constructed component with 1 mm noise. Its predeclared 0.05 component and global MAE targets produced component MAE 0.0406 over 67 predictions out of 112 components, global MAE 0.0897 over two of seven stages, and conditional interval coverage 0.6429 with mean width 0.4163. Thus the global accuracy and interval reliability gates failed. The pilot artifact is `/tmp/yolo-p6-building-evaluation.json` on the local workstation. No claim of validated completion bounds or Phase 7 readiness is made.

The existing base JupyterLab server and an isolated Python 3.10 kernel were configured on hydro1. The latter exposes the existing `yolo-pro3d` packages without modifying that Conda environment. Loopback binding and token-authenticated login were checked through an SSH tunnel. Two templates ran with nbclient, including a CUDA tensor operation on the RTX 6000 Ada and Plotly HTML generation at `~/YOLO-3DPro/notebooks/outputs/sddpm_debug.html`. Manual browser rendering and the remaining notebook templates are not verified. See `jupyter_setup.md` for exact access instructions.

The building generator does not yet provide all requested geometry, visibility simulation, Phase 3 annotations, checksum validation or workload variants. GeoTransformer and PTv3 remain non-operational. The OBB/ICP diagnostic remains limited. Full evaluation, ablations and branch compatibility tests remain incomplete. Phase 4 autonomous alignment remains blocked and Phase 5 itself remains partially ready.

Final post-change regression used `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/hpclab-lananh/anaconda3/envs/yolo12-pt/bin/python -m unittest discover -s tests` locally, with 91 passing and eight CUDA tests skipped out of 99. On hydro1, the equivalent `~/miniconda3/envs/yolo-pro3d/bin/python -m unittest discover -s tests` command with `YOLO_PHASE2_TEST_DEVICE=cuda:0` and `CUDA_VISIBLE_DEVICES=GPU-3d2f2676-1b1f-78e6-bbbd-e5c913375791` passed all 99. Python versions were local 3.11.14 and remote 3.10.18, with remote PyTorch 2.3.1+cu121. The remote controlled pilot used the same 64-point, two-floor, 1 mm-noise configuration and reproduced the local metrics. Its workload and report are under `/tmp/yolo-p6-building-run-sSbaDD` on hydro1.
