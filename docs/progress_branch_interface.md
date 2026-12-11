# Controlled progress-branch comparison

`scripts/compare_progress_branches.py` reads identical Phase 4 controlled geometry for the learned and analytical branches. It loads an explicit Phase 5 checkpoint. Supervision is read only after all inference completes. Both results refer to the same component IDs and summed-component-volume progress convention. The analytical branch uses a declared visible-frontier assumption, which is privileged in this experiment.

The persistent Phase 5 checkpoint and the original test workload yielded 67 common component predictions out of 112. On those common components, learned MAE was 0.0878, analytical MAE was 0.0406 and mean absolute disagreement was 0.0704. These are small synthetic controlled results and do not establish real-world accuracy. Full checkpoint-input leakage tests, global branch aggregation comparison and valid interval calibration remain incomplete.
