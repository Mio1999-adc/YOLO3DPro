# Phase 5 readiness report

Phase 5 is partially ready. The geometry branch, controlled input adapter, synthetic dataset prototype, training and checkpoint inference execute, but mandatory validation and observation-simulation requirements remain open.

A short hydro1 run used 8 training scenes, 2 validation scenes and 2 test scenes, with 224, 56 and 56 component-stage samples respectively. The model trained for 100 steps on the RTX 6000 Ada selected by UUID. Initial training MAE was 0.2983 and final training MAE was 0.0462 among 173 valid training samples. On 42 valid test samples, MAE was 0.0456, RMSE 0.0569, median absolute error 0.0366 and P90 absolute error 0.0872. Fourteen of 56 test samples were unavailable. The training-mean baseline had MAE 0.2976 on valid test samples. These numbers concern simplified synthetic boxes and exclude unavailable observations.

A saved-checkpoint inference on a controlled Phase 4 held-out export returned three numeric predictions and abstained for the unmatched component. An autonomous low-confidence export produced four unavailable predictions. A bounded resumed run executed on hydro1. Local synthetic unit tests cover Phase 4 format reading, empty observations, masked pooling, point order, finite gradients, model checkpoint round-trip, volume-label range and split disjointness.

Important outstanding work includes additional physically representative construction stages and independent partial visibility, spatial occlusion, outlier and alignment-perturbation conditions, validation of actual generated mesh volumes, a full supervision leakage regression, comprehensive grouped held-out evaluation, training/validation selection robustness, broader checkpoint resume testing, and complete learned-feature configuration validation. The synthetic run does not establish real-world accuracy or autonomous end-to-end readiness. Phase 4 remains partially ready for controlled downstream development.

The diagnostic observed-extent baseline achieved 0.1846 MAE and the point-count-ratio baseline achieved 0.2768 MAE on those same valid test samples. These ratios depend on the synthetic sampling policy and are not progress labels. Test MAE by class was 0.0421 for columns, 0.0453 for beams, 0.0501 for walls and 0.0449 for slabs.

## Mandatory gates

| Gate | Status | Remaining evidence |
| --- | --- | --- |
| A — dataset correctness | BLOCKED | Full independent observation simulation and mesh-volume verification |
| B — geometry encoding | PASS WITH NONCRITICAL DEFERRED REQUIREMENTS | More extensive learned-feature configurations remain |
| C — fusion and regression | BLOCKED | Optional Phase 3 feature path and separate module-update validation |
| D — training and checkpoints | BLOCKED | Full annotation-free checkpoint and resume regression coverage |
| E — reliability and leakage | BLOCKED | End-to-end supervision perturbation and split leakage checks |
| F — controlled held-out evaluation | BLOCKED | Density, occlusion and alignment-sensitivity diagnostics |
| G — downstream integration | BLOCKED | Complete output contract and mandatory acceptance validation |

Local regression ran 90 tests with 82 passing and eight CUDA tests skipped. The hydro1 regression passed all 90 tests with the RTX 6000 Ada selected by UUID. Training used the existing Python 3.10 and PyTorch environment. No changes to Phase 4 completion status were made.
