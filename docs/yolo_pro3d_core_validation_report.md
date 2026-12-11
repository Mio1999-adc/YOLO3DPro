# Core recovery validation report

YOLO-Pro3D remains incomplete. The evidence below is restricted to small synthetic workloads and explicitly identified controlled geometry. The persistent run is `~/YOLO-3DPro/results/core_recovery/run-fhEuSg/` on hydro1.

## Workload

`datasets/synthetic_buildings/core_recovery_fhEuSg/` contains 21 samples, three building IDs, 336 component records and separate train, validation and test buildings. It includes columns, beams, walls and slabs, seven construction stages, variable point counts, noise, synthetic clipping and random yaw and translation. The existing structural validator passed. All buildings use the same parametric template, and semantic, instance and prism annotations for raw perception training have not been validated for this dataset. The original workload is preserved at `datasets/synthetic_buildings/phase6_original/`.

## Perception

The preserved Phase 3 checkpoint was resumed for 12 GPU optimizer steps across six epochs. Logged total loss on successive batches was 1.5482 at step 101 and 1.3917 at step 112. These batches differ and do not establish overfitting. The saved checkpoint was reloaded for held-out testing. At score threshold 0.25 and IoU 0.25, there were 96 predictions, six ground-truth boxes and zero matched detections. Semantic accuracy was 0.6065 and mean IoU 0.2358. Instance precision was 0.1176 and recall 0.6667. All 34 predicted prisms were degenerate. This is a significant false-positive and geometry-quality blocker. The bounding-prism failure is consistent with fragmented and sparse predicted instances; it requires further controlled diagnosis. The perception pilot did not separately measure peak GPU memory or run validation-based model selection.

## Alignment

With oracle segmentation and estimated prisms, both fixture scenes remained `LOW_CONFIDENCE`. With predicted segmentation, the new end-to-end diagnostic produced `LOW_CONFIDENCE` and `AMBIGUOUS`. The prior exact point-set test establishes recovery in an easier known-correspondence geometry case. Controlled alignment used supplied pose and correspondences. Prior analysis in `autonomous_alignment_validation.md` records partial-geometry pose errors. The alignment validation script passed its nine focused checks but exits nonzero because the broader gate is incomplete.

## Learned progress

The preserved Phase 5 checkpoint initialized a five-epoch controlled-building pilot. Validation selected epoch 2. Test component MAE was 0.02995, RMSE 0.04618 and coverage 67/112. Building MAE was 0.02490, RMSE 0.02491 and coverage 2/7, computed only where every component was available. The remaining buildings were unavailable, including unobserved components. The peak allocated GPU memory was approximately 29.7 MB and the learning rate was 0.0001. A subsequent three-epoch run with dataset fingerprinting produced the same selected epoch and metrics, and its checkpoint was successfully resumed. Histories and predictions are in `progress/`, `progress-v2/` and `progress-resumed/`. The closely related synthetic building templates and oracle alignment limit generalization claims.

## SD-DPM and fusion

The controlled assumed-frontier SD-DPM test returned 44/112 component point estimates with MAE 0.03114. The conservative interval covered all 112 labels and had mean width 1.0. No complete building point estimate was available. These results do not validate the visible-frontier assumption under occlusion. On 44 common component inputs, learned MAE was 0.02367, analytical MAE was 0.03114 and mean disagreement was 0.02844. Both branches used the same input fingerprints. Wall and slab general completion, calibrated informative bounds, and validated adaptive fusion remain open.

## End-to-end and notebooks

The controlled two-scene pipeline used supplied transforms and oracle component associations after actual perception inference. Both final building statuses were `UNKNOWN_COMPONENTS`. The autonomous two-scene pipeline consumed predicted components, retained unreliable alignment statuses and produced no complete building estimate. Both sets of intermediate outputs are in `full-controlled/` and `full-autonomous/`. The pipeline does not establish validated complete scene-level prediction.

The available notebook templates and access instructions are in `yolo_pro3d_testing_guide.md`. The new core-recovery notebook executed through the registered hydro1 kernel and saved `results/core_recovery/run-fhEuSg/core-recovery-executed.ipynb`. Its interactive Plotly views use embedded HTML because the kernel lacks the nbformat dependency required by the standard Plotly MIME renderer. It is a diagnostic and does not replace the requested full training, testing and visualization suite. Full browser rendering remains unverified.

## Readiness

| Area | Status |
| --- | --- |
| Perception | Trainable, poor held-out detection and prism quality |
| Alignment | Controlled path works, autonomous recovery unverified |
| Learned progress | Controlled synthetic training and testing work with substantial missing coverage |
| SD-DPM | Assumption-dependent point estimates and uninformative physical bounds |
| Fusion | Validity-aware controlled execution, adaptive gate unavailable |
| Controlled end-to-end | Executes with oracle geometry and incomplete buildings |
| Autonomous end-to-end | Executes with rejected or ambiguous alignment, unavailable results |
| JupyterLab | Existing environment and partial notebook coverage |
