# Phase 7 progress result interface

`scripts/infer_progress.py` writes a JSON list of component results. Each record identifies the sample, optional scene, CAD and observed component, estimator, nullable progress, validity and status, alignment status and provenance, feature availability, frame, unit and checkpoint. An unavailable prediction has null progress and an explicit reason. Controlled and autonomous provenance remain distinguishable. Progress labels and future Phase 6 estimates are separate from the inference record. This interface does not implement branch fusion.

## Controlled Phase 6.5 evidence

Controlled component comparisons may consume the preserved workload and saved learned checkpoint through `scripts/compare_progress_branches.py`. SD-DPM point estimates are assumption-dependent. Its current physical volume intervals are `[0, 1]` and uninformative. Region surface support does not classify solid occupancy. Phase 7 integration remains blocked on completion and uncertainty correctness, workload validation and branch-interface gates.
