# Existing training workflow

Phase 3 perception training uses `scripts/train_perception.py`; Phase 5 progress training uses `scripts/train_progress.py`. The latter consumes a synthetic dataset directory containing `splits.json`, separate `supervision.json`, and Phase 4 aligned-scene exports. Use `--resume` with a compatible saved checkpoint and a new output directory. Existing checkpoints and previous outputs must not be overwritten.

The notebook `08_training_pilot.ipynb` executed two GPU steps with a new output directory on hydro1. This is a bounded trainability check. A unified staged training controller and validated joint fine-tuning do not yet exist. There is no SD-DPM neural training stage.
