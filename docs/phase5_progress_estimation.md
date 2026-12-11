# Phase 5 progress prototype

The current branch is a CPU-compatible PyTorch model in `yolo_pro3d.progress`. `components_from_aligned` reads the Phase 4 JSON/NPZ interchange, transforms both point sets into the aligned reference prism frame and divides both by the largest reference dimension. Reference dimensions in metres remain separate input descriptors. Observation and reference PointNet-style encoders use independent shared MLPs and masked max pooling. Their embeddings, differences, products and geometry descriptors feed an MLP and sigmoid regression head. Optional fixed-size Phase 3 features can be supplied to `ProgressModel`, although the current training CLI trains geometry-only models.

Inference accepts controlled or successful alignment with at least three observed points. Missing geometry and uncertain autonomous alignment produce unavailable progress. `infer_progress.py` loads a saved checkpoint and writes component records, including alignment status and provenance. Progress supervision is stored separately from Phase 4 geometry and is not read by inference.

The synthetic generator creates axis-aligned boxes for columns, beams, walls and slabs. A construction stage is represented by a box grown along one designated axis with constant cross-section. Its volume fraction is the progress label. It then samples the constructed surfaces independently, varies point density, adds Gaussian noise and can entirely occlude components. Empty observations are not labeled as zero by the estimator. The simulator does not yet implement all requested observation conditions or realistic construction geometry.

Example commands for an existing environment

```sh
python scripts/generate_progress_dataset.py --output-dir /tmp/progress-data
python scripts/train_progress.py --dataset /tmp/progress-data --output-dir /tmp/progress-model --steps 100
python scripts/infer_progress.py --aligned-scene /path/to/sample_0000 --checkpoint /tmp/progress-model/best.pt --output /tmp/progress-predictions.json
python scripts/validate_progress.py --output /tmp/progress-validation.json
```

Training uses AdamW and masked Smooth L1 loss, skips batches without valid supervised observations, selects checkpoints on validation MAE and evaluates a separate test split. The validation command returns nonzero while mandatory Phase 5 gates remain incomplete. The short synthetic results are implementation checks, not evidence of real-site accuracy. Phase 4 autonomous alignment remains unreliable.
