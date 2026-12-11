# Phase 6.5 completion report

## Readiness

- SD-DPM PARTIALLY READY — LIMITED SUPPORT OR VALIDATION REMAINS.
- BUILDING WORKLOADS PARTIALLY READY.
- BRANCH COMPATIBILITY PARTIALLY VERIFIED.
- JUPYTER WORKSPACE PARTIALLY READY.
- AUTONOMOUS ALIGNMENT BLOCKED.
- NOT READY FOR PHASE 7 — CRITICAL CORE DEPENDENCIES REMAIN.

## Artifact preservation

All requested temporary sources were available. The workload, evaluation and complete Phase 3 and Phase 5 run directories were copied to persistent locations. Both checkpoint models were instantiated and loaded. All 21 workload JSON/NPZ pairs resolve. The source and destination SHA-256 hashes for 732 file records were verified. The pre-existing HTML export retained its original hash. The registry is `artifact_registry.md`, and the machine-readable manifest is `~/YOLO-3DPro/artifacts/manifests/phase6_original.json` on hydro1.

## Estimator and failure analysis

The existing density, spacing, covariance and matching code was retained. A linear or planar rectangular-prism decomposition provides volume-weighted regions and records unique surface support. Region material state remains `UNKNOWN` because matched surface points alone do not prove filled volume or free space. The constant-section linear estimator remains assumption-dependent and requires an explicit growth direction and declared visible frontier. General wall and slab material-volume estimation, openings, disconnected regions and sensor-aware visibility are not implemented.

The 45 unavailable original test-building estimates were all zero-progress components with no reliable constructed observation. Thirty-five had no matched points, and ten had fewer than five matched points. Without sensor free-space evidence, their absence is ambiguous. Of 40 original conditional interval violations, 39 actual values exceeded the assumed upper bound and one fell below the lower bound. The 5 cm frontier error assumption was not generally valid.

The estimator now retains those conditional bounds as uncalibrated diagnostics and reports `[0, 1]` as the conservative material-volume interval. The interval is deliberately uninformative. Global bounds weight component bounds by validated component volume, and unknown volume reflects the volume-weighted unresolved interval width. No claim of improved informative coverage is made.

## Original workload comparison

| Measure | Original conditional pilot | Current conservative output |
| --- | ---: | ---: |
| Component MAE on estimates | 0.0406 | 0.0406 |
| Component point-estimate coverage | 67 / 112 | 67 / 112 |
| Global MAE on estimates | 0.0897 | 0.0897 |
| Global point-estimate coverage | 2 / 7 | 2 / 7 |
| Component interval availability | 112 / 112 | 112 / 112 |
| Component interval coverage | 64.3% | 100% |
| Mean interval width | 0.4163 | 1.0 |
| Global unresolved volume fraction | Not recorded in original report | 100% with current vacuous bounds |

The original 0.05 global MAE target remains unmet. Broader calibration, multiple visibility conditions, and rigorous decomposition evidence are required.

## Workload and branch compatibility

The preserved workload has three two-floor buildings, 16 components each and seven samples per split, for 21 samples and 336 component records. Stage fractions are 0, 0.1, 0.3, 0.5, 0.7, 0.9 and 1. The generator uses a deterministic component-order growth model, 64 surface points per constructed component and 1 mm Gaussian noise. It uses summed component material quantities, including overlaps. Integrity validation passed for files, reference volumes, labels, metre frames, inverse transforms and building-ID split isolation. Wider geometry, sensor realism, density and occlusion conditions, annotation integrity and duplicate-template leakage checks remain open.

The preserved Phase 5 checkpoint and the analytical branch ran on identical controlled test samples. Each produced 67 estimates out of 112 components, all common. The common-component learned MAE was 0.0878, analytical MAE 0.0406 and mean absolute disagreement 0.0704. The analytical branch used the privileged visible-frontier assumption. The results are serialized at `~/YOLO-3DPro/results/phase6_5/validation-nEP2W8/branches.json`. The evaluator accesses labels after inference. A focused test mutates a separate supervision file without changing SD-DPM output, but the complete requested leakage suite is not yet established. Branch compatibility remains partial.

## Jupyter and baseline status

Authenticated JupyterLab is running on hydro1's loopback interface. The `yolo-pro3d` kernel executed actual CUDA work and the templates `04_sddpm_completion.ipynb`, `08_training_pilot.ipynb` and `09_branch_comparison.ipynb` executed. The bounded training run is at `~/YOLO-3DPro/results/phase6_5/notebook_runs/train-a3ueran2/model`, and the branch notebook output is at `~/YOLO-3DPro/results/phase6_5/notebook_runs/branches-jaqi0_kb`. A new interactive HTML output is `~/YOLO-3DPro/notebooks/outputs/sddpm-zqn53dna/sddpm_debug.html`. Manual browser rendering has not been verified. The complete requested notebook suite is not yet implemented.

OBB/ICP remains a limited diagnostic. GeoTransformer and PTv3 have not been installed or executed. Autonomous alignment is a separate unresolved upstream dependency. Refer to `jupyter_setup.md`, `notebook_user_guide.md`, `sddpm_component_estimators.md`, `sddpm_visibility_and_bounds.md`, `building_workload_validation.md` and `progress_branch_interface.md` for detailed contracts and limitations.

## Final regression and inspection

Final local regression after source changes ran 101 tests, with 93 passing and eight CUDA tests skipped. Final hydro1 regression ran 101 tests, all passing, with RTX 6000 Ada UUID `GPU-3d2f2676-1b1f-78e6-bbbd-e5c913375791`. Local Python was 3.11.14 and hydro1 used Python 3.10.18 with PyTorch 2.3.1+cu121. The final conditional failure analysis is `~/YOLO-3DPro/results/phase6_5/failure-analysis-my3fwL.json`.

An attempt to open a local copy of the generated HTML through the in-app browser was rejected by its browser URL policy because `file:` URLs are blocked. The browser policy also prohibited indirect workarounds. Notebook execution and HTML generation succeeded, but visual browser inspection remains unverified. No authentication tokens are stored in this report.
