# Phase 3 dependency-based completion report

**PHASE 3 COMPLETE — READY FOR PHASE 4**

Gates A–G pass the revised functional criteria below. This is a software and controlled-synthetic readiness decision. The original broader Phase 3 acceptance criteria, including extensive real-data validation and experimental evaluation, are not fully satisfied. The synthetic detector has low held-out precision and recall and has not been evaluated on real construction data.

## Gates A–G

| Gate | Status | Mandatory evidence and limitations |
| --- | --- | --- |
| A — assignment and dataset | PASS WITH NONCRITICAL DEFERRED REQUIREMENTS | `perception/assignment.py` uses one size-selected level, oriented containment, bounded nearest fallback and deterministic conflict resolution. CPU tests cover multiple same-class objects, rotations, occlusion, background, missing annotations, unmatched objects, batch isolation, full SO(3) encoding and degenerate rotations. Frame mismatches are rejected. More real-data taxonomy and geometry cases are deferred. |
| B — independent and joint trainability | PASS | GPU tests exercise actual detection and segmentation losses independently, verify nonzero gradients and optimizer updates in the VFE and relevant heads, and run joint training with partial supervision. An unsupervised batch now skips optimizer updates and weight decay. |
| C — instance learning and grouping | PASS WITH NONCRITICAL DEFERRED REQUIREMENTS | CPU tests verify compactness, separation, same-class grouping, empty inputs, observed-centroid offsets, finite gradients and sample-local repeated IDs. The GPU test exercises the instance head and shared backbone. Larger-scale clustering behavior is deferred. |
| D — NMS, association and geometry | PASS WITH NONCRITICAL DEFERRED REQUIREMENTS | CPU tests check arbitrary-rotation IoU, symmetry, containment, identical/disjoint/partial boxes, class and batch-aware NMS, ties and invalid dimensions. Association now uses global one-to-one contained-point matching, with a conflict regression test. Object records retain original point IDs, frame, pooled features and prism validity; single-point/collinear cases stay explicitly invalid. Large-scale NMS performance is deferred. |
| E — checkpoint and annotation-free inference | PASS | A CUDA test trains, saves and loads a new model and optimizer, compares coordinate-aligned raw detections and point outputs, and checks decoded predictions. A second test removes boxes, labels, progress and a supplied transform before preprocessing and compares inference outputs. Resume rejects mismatched class counts, feature ordering and orientation convention. |
| F — controlled learning and held-out diagnostics | PASS WITH NONCRITICAL DEFERRED REQUIREMENTS | Six deterministic scenes provide four training and two scene-disjoint held-out samples, each with 108 points, multiple classes, two same-class instances, 3D rotations, partial surfaces, background and an occluded CAD component. One 100-step supervised run and held-out diagnostics completed. Controlled oracle geometry is separately labeled and exported. Poor accuracy is recorded below; no threshold was imposed. Real-data accuracy and larger workloads remain deferred. |
| G — final local and remote validation | PASS | The latest local suite collected 77 tests, passed 69 and skipped 8 explicit CUDA tests. The same suite passed all 77 on hydro1 with CUDA enabled. Commands and environment are below. |

## Defects corrected

The training loop skips optimizer updates on batches without valid supervision, including weight decay. Resume validates model configuration, class IDs, feature ordering and the 6D orientation convention. Perception checkpoints now save epoch, step, optimizer state and explicit numeric class taxonomy. Detection focal loss uses bounded positive weighting after diagnostics showed negative-site dominance suppressed positive scores. Detection-to-mask association now optimizes one-to-one overlap globally instead of greedily consuming a competing box. Near-collinear 6D rotation predictions use higher-precision orthogonalization and a stable fallback after a CUDA regression exposed invalid rotation matrices. Missing annotations are excluded from evaluation metrics.

## Architecture and testing

The synthetic configuration has 79,569 parameters, a residual backbone and FPN/PAN, three detection and semantic class IDs, a 12-channel point/detection head width, 16-dimensional instance embeddings and full SO(3) box rotations. Detection uses sigmoid class scores; semantic segmentation uses masked cross-entropy. Instance center targets are centroids of observed labeled points. CAD geometry, observation prisms and learned detection boxes remain distinct.

Local environment is Python 3.11.14, PyTorch 2.2.2+cu121, NumPy 1.26.4, SciPy 1.13.0 and Trimesh 4.9.0. `python -m unittest discover -s tests -q` ran 77 tests with 69 passed, 0 failed and 8 CUDA skips. Remote hydro1 used Python 3.10.18, PyTorch 2.3.1+cu121, CUDA runtime 12.1, spconv 2.3.6, NumPy 1.26.4, SciPy 1.15.3 and Trimesh 4.9.0. With `CUDA_VISIBLE_DEVICES=GPU-3d2f2676-1b1f-78e6-bbbd-e5c913375791 YOLO_PHASE2_TEST_DEVICE=cuda:0`, the full suite ran 77 tests with 77 passed, 0 failed and 0 skipped. The selected RTX 6000 Ada is PCI `00000000:41:00.0`.

The checkpoint test executes independent task updates, restores a fresh model and optimizer, and compares coordinate-aligned detection logits and regression output, semantic logits, embeddings, offsets and decoded results. The leakage test removes annotations and a ground-truth transform before preprocessing and compares raw and decoded inference outputs. A separate resumed training run restored the 100-step checkpoint and completed step 101 with finite gradient L2 norm 1.423 and maximum absolute gradient 0.226.

## Synthetic training and held-out results

The final bounded run used four training scenes and two distinct-layout held-out scenes, batch size two and 100 optimizer steps. Each observation contains 108 points. The first and last logged training batches differ, so the following values are a bounded-run summary rather than matched-batch convergence statistics. Total loss changed from 3.9771 to 1.4967, classification from 0.6756 to 0.2803, center from 0.3275 to 0.1456, dimension from 0.5884 to 0.0820, rotation from 0.2693 to 0.0076, semantic from 1.1221 to 0.7845, instance embedding from 0.9535 to 0.1753, and offset from 0.0407 to 0.0214.

On the training scenes at confidence 0.25 and oriented IoU 0.25, initial versus final detection recall changed from 0/12 to 8/12, semantic point accuracy from 0.2963 to 0.6366, and matched-instance recall from 4/12 to 8/12. Initial and final predictions were generated from actual saved checkpoints. These are training-set diagnostics, not held-out accuracy.

On two held-out scenes at the same thresholds, detection matched 1 of 6 ground-truth boxes among 95 predictions, with precision 0.0105, recall 0.1667, matched mean oriented IoU 0.3386, center error 0.4506 m, dimension error 0.9278 m and symmetry-adjusted orientation error 0.2762 rad. Semantic point accuracy was 0.5833, class IoUs were 0.0000, 0.5755 and 0.0571, and mean IoU was 0.2109. Instance matching found 4 of 6 ground-truth instances among 34 predictions, with precision 0.1176, recall 0.6667 and matched mean mask IoU 0.9531. There were 6 valid and 28 degenerate observed prisms, 4 detection/mask associations and 121 unmatched predictions. These results show limited generalization and substantial overprediction.

The previous six-point ten-step run reduced total training loss from 5.2129 to 4.7866 and remains historical evidence only. In an intermediate unweighted 100-step run, held-out detection recall was zero; positive-site mean training IoU increased from 0.0358 to 0.2569 while positive scores decreased. The bounded-positive-weight run increased positive-site confidence and produced the diagnostics above. This small experiment does not establish performance improvements on real data.

## Phase 4 input modes and artifacts

`scripts/infer_perception.py` produces learned JSON/NPZ predictions at `/tmp/yolo-p3-final-learned` on hydro1. `scripts/export_controlled_geometry.py` separately produces oracle-assisted held-out geometry at `/tmp/yolo-p3-final-controlled`. `tests/fixtures/perception_scenes/*_truth.json` contains explicitly labeled oracle identities and known identity transforms. These controlled fixtures are for algorithm-only testing and must not substitute for learned outputs in end-to-end evaluation. The detailed contract is in `phase4_interface.md`.

The final training checkpoint and JSONL losses are at `/tmp/yolo-p3-scenes-v3-final`, held-out metrics at `/tmp/yolo-p3-v3-heldout.json`, and initial/final training diagnostics at `/tmp/yolo-p3-v3-initial-train.json` and `/tmp/yolo-p3-v3-final-train.json`. The regenerated `scene_*_truth.json` and fixture generator are local version-control candidates. All repository files remain untracked, with no commit or push performed.

## Deferred work

Real construction taxonomy and datasets, larger scenes, improved detection precision, broader architecture alternatives, optimized NMS, extensive training and benchmark accuracy remain deferred to the relevant integration and evaluation gates in `deferred_requirements.md`. The original exhaustive Phase 3 criteria remain incomplete. None of the synthetic results supports a real-world accuracy claim.
