# Aligned-geometry progress pipeline

`yolo_pro3d.progress_pipeline.predict_aligned_scene(path, checkpoint_path, alignment_mode=..., fusion_config=...)` runs the existing learned progress model and SD-DPM on one Phase 4 JSON/NPZ export. Its scope starts with aligned geometry. It is not the complete perception-to-progress pipeline. The result includes per-component learned, analytical and fused outputs, volume-weighted building aggregation, provenance, fingerprint, alignment status and runtime. Existing low-confidence or ambiguous autonomous exports remain unavailable.

The CLI `scripts/run_progress_pipeline.py` requires the aligned-scene prefix, checkpoint, explicit `CONTROLLED_ORACLE` or `AUTONOMOUS_ESTIMATED` mode, and a new output filename. Without `--allow-single-branch`, fixed fusion abstains when a branch is invalid. Analytical estimates marked `ASSUMPTION_BASED_ESTIMATE` are not promoted to valid.
