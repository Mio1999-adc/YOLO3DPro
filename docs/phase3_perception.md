# Phase 3 perception prototype

The model consumes the Phase 2 `InferenceBatch` and uses P1–P3 neck features, or F1–F3 in backbone-only mode, for decoupled per-active-voxel classification and box regression. The point branch retrieves F0 features in original-point order and concatenates each retained point's XYZ offset from its input voxel center. It predicts semantic logits, an instance embedding and an offset to the observed instance centroid. CAD stays separate from the feature extractor.

The class taxonomy is configured explicitly in `configs/perception.yaml`. The included three-class configuration is for the synthetic fixture and uses semantic class 0 as background. Class scores are per-class sigmoid probabilities with no separate objectness branch.

Boxes use XYZ centers, positive XYZ dimensions and a rotation matrix whose columns are local box axes. Center offsets and log dimensions are normalized by feature-level spacing. Orientation uses the first two rotation columns as a continuous 6D representation; Gram–Schmidt conversion yields a proper rotation, with a deterministic fallback for degenerate predictions. Rotation loss permits 180-degree local-axis flips that represent the same rectangular box. Other symmetries are not yet covered.

The deterministic assigner selects one feature scale by the ratio of object size to spacing, then selects the closest occupied sites inside each oriented box. If none are inside, it can select nearby sites within an explicit distance. Unmatched objects are reported. Missing detection annotations are ignored instead of labeled background. Zero-visibility boxes are not positive targets.

Losses include focal classification, Smooth L1 center and log-dimension regression, symmetry-aware orientation regression, masked semantic cross-entropy, per-sample discriminative embedding loss and observed-centroid offset loss. Empty supervision contributes zero. Weights are configurable through the Python loss API. The offset target is the centroid of labeled visible points and does not represent a complete CAD object center or construction progress.

Postprocessing uses per-class sigmoid scores, arbitrary-rotation cuboid intersection via half-space plane intersections and SciPy convex hull, and class-aware NMS with AABB broad-phase rejection. Instance grouping connects same-class predicted centers using a KD-tree and an embedding distance threshold. Object records preserve original point indices, observed points, their fitted PCA prism, pooled point features and optional predicted detection. Predicted boxes, observed prisms and CAD prisms are separate geometries.

Example commands require an existing CUDA/spconv environment and use a new output directory for each run.

```sh
python scripts/train_perception.py --manifest tests/fixtures/construction/manifest.json --device cuda:0 --epochs 10 --max-steps 10 --batch-size 2 --output-dir /tmp/p3-train
python scripts/infer_perception.py --checkpoint /tmp/p3-train/checkpoint.pt --manifest tests/fixtures/construction/manifest.json --device cuda:0 --output-dir /tmp/p3-infer
python scripts/validate_perception.py --manifest tests/fixtures/construction/manifest.json --device cuda:0 --output-report /tmp/p3-validation.json
```

An optional `--validation-manifest` computes validation losses and rejects shared CAD paths as a conservative scene-separation check. Other held-out prediction metrics remain unimplemented. The synthetic fixture is too small to establish generalization. Loss reduction on it is training-set evidence only. More mandatory correctness and inference tests are identified in the completion report.

## Dependency-gate update

`scripts/generate_perception_fixture.py --output-dir <new-directory>` generates four training scenes and two separately designed held-out scenes. Each observation has 108 points, arbitrary XYZ rotations, two same-class beam instances, a column, partial visible surfaces and background. An occluded component is present in each CAD scene and excluded from observed detection labels. Files named `*_truth.json` are explicitly oracle-assisted evaluation data and are never inference features.

Detection-to-mask association uses a global one-to-one assignment that maximizes the number of segmented points inside same-sample, same-class oriented detections. Detection confidence breaks equal-count ties. Pairs with zero overlap stay unmatched, and unmatched masks and detections remain accessible. This is a geometry heuristic, and does not establish CAD correspondence.

Classification uses sigmoid focal loss with positive-class terms weighted by the ratio of valid to positive sites, capped at 20. Batches with no detection, semantic or instance supervision skip the optimizer update, including weight decay. Checkpoints preserve optimizer state, model configuration, feature order, step, epoch and the 6D orientation convention. `scripts/evaluate_perception.py` reports class-aware one-to-one synthetic diagnostics, excluding missing annotations. `scripts/export_controlled_geometry.py` exports explicitly oracle-assisted test inputs, separate from learned predictions.
