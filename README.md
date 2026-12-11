# YOLO-Pro3D

YOLO-Pro3D is a research project for geometry-aware construction progress estimation from CAD designs and UAV observations. Phase 1 prepares data for later sparse 3D detection, segmentation, alignment, and progress estimation. See [Phase 1 pipeline details](docs/phase1_dataset_pipeline.md) and [completion status](docs/phase1_completion_report.md).

## Repository

- `yolo_pro3d/` contains the schema, loaders, preprocessing, voxelization, annotations, alignment preparation and integrated sample.
- `configs/dataset.yaml` configures preprocessing, voxelization and labels.
- `scripts/` contains dataset validation, synthetic fixture generation, environment checks and synchronization.
- `tests/` contains CPU tests and small synthetic fixtures.
- `models/` and `datasets/` are reserved for later research and remote dataset storage.

## Environment and workflow

The target is Python 3.10 with NumPy 1.26.4, SciPy, Trimesh, PyYAML, PyTorch with CUDA and spconv. Geometry and validation are CPU compatible. The local Ubuntu checkout is authoritative. The configured `scripts/remote_sync.sh` synchronizes code to hydro1 and excludes datasets, outputs, caches, checkpoints and private configuration. GPU execution uses the remote `yolo-pro3d` environment.

```sh
python scripts/generate_synthetic_dataset.py
python -m unittest discover -s tests -v
python scripts/validate_dataset.py --manifest tests/fixtures/construction/manifest.json \
  --config configs/dataset.yaml --check-geometry --check-annotations \
  --check-alignment --check-voxelization --output-report /tmp/phase1-validation.json
bash scripts/remote_sync.sh
```

For a short GPU check on hydro1, inspect `nvidia-smi` first and choose an appropriate device.

```sh
~/miniconda3/envs/yolo-pro3d/bin/python scripts/sparse_cuda_smoke_test.py --device cuda:0
```

## Data and configuration

A version 1 JSON or YAML manifest contains `schema_version` and `samples`. Each sample has an `id` and `cad` and `uav` records with `path`, `frame` and `unit` fields. Supported units are m, cm, mm, ft and in. Relative geometry paths resolve under `--dataset-root`, or the manifest directory. The [construction fixture](tests/fixtures/construction/manifest.json) shows labels and a sample with missing annotations.

CAD supports OBJ, PLY, STL and GLB. Scene instances retain identifiers and transforms. UAV data supports PLY, XYZ and CSV with XYZ, optional RGB and optional intensity. A supplied 4 × 4 `uav_to_cad` matrix maps scan points to CAD coordinates. Optional detection labels include class ID or name, center, positive dimensions, 3 × 3 orientation, frame and component ID. Segmentation has one semantic class per original point, optional instance IDs, and -1 or null for missing labels. Progress labels reference CAD component IDs and hold values in [0, 1] or null.

Preprocessing options, voxel origin and size, and label voting are in `configs/dataset.yaml`. Sparse coordinates use [batch, z, y, x]. Features contain count, mean center offsets, mean RGB and intensity, and RGB/intensity availability flags. A density feature is optional. Bounding prisms and frame mappings are described in the pipeline document.

## Current status

Phase 1 supplies the dataset foundation and alignment preparation. Its remaining exhaustive requirements are tracked in the Phase 1 completion report and deferred requirements register.

## Phase 2 prototype

Phase 2 provides a sparse voxel feature extractor with configurable residual/CSP blocks and FPN/PAN modes. Its dependency-based acceptance gates passed for Phase 3, with noncritical requirements deferred. It uses spconv and preserves the Phase 1 sparse voxel and CAD interfaces. The current status and outstanding acceptance work are documented in [the Phase 2 report](docs/phase2_completion_report.md), and the architecture and coordinate conventions are in [the technical document](docs/phase2_backbone.md).

```sh
python -m unittest discover -s tests -v
python scripts/validate_backbone.py --device cuda:0 --check-backward --check-optimizer --output-report /tmp/phase2-validation.json
python scripts/profile_backbone.py --device cuda:0 --point-count 10000 --output-dir /tmp/phase2-profile
```

The dependency-based Phase 3 data contract is documented in [the interface guide](docs/phase3_interface.md). The [requirements register](docs/deferred_requirements.md) records later validation and research work.

## Phase 3 perception prototype

The initial perception code adds anchor-free full-rotation box assignment, detection and point-level semantic/instance heads, multi-task losses and CPU oriented NMS. Dataset-driven GPU smoke validation and a short synthetic training run have executed. Phase 3 passed dependency-based functional gates for Phase 4; real-data accuracy and broader experimental criteria remain unverified. See [the Phase 3 report](docs/phase3_completion_report.md), [perception details](docs/phase3_perception.md), and [the preliminary Phase 4 interface](docs/phase4_interface.md).

## Phase 5 progress prototype

A controlled-alignment progress model, synthetic generator, training CLI and inference CLI are available in `yolo_pro3d/progress` and `scripts/*progress*.py`. Phase 5 remains partially ready. See [the Phase 5 design](docs/phase5_progress_estimation.md) and [completion report](docs/phase5_completion_report.md) for the measured results and outstanding gates.

## Phase 6 geometry prototype

The SD-DPM prototype and an OBB/ICP surface-coverage diagnostic are available in `yolo_pro3d/sddpm`, `yolo_pro3d/baselines`, and their scripts. Surface coverage and unknown component volume are reported explicitly. Phase 6 acceptance remains incomplete. See [Phase 6 geometry notes](docs/phase6_sddpm.md) and [dataset acquisition status](docs/dataset_acquisition.md).

## Phase 7 branch integration prototype

`run_progress_pipeline.py` executes learned and analytical progress branches from an existing aligned-scene export with explicit validity-aware fusion. The full perception-to-progress architecture and autonomous alignment are not yet verified. See `docs/dual_branch_fusion.md` and `docs/remaining_implementation_audit.md`.
