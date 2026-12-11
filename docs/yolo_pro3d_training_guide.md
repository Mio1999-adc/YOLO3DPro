# YOLO-Pro3D training guide

Commands below use the preserved hydro1 installation and create new output paths. Substitute unused paths for subsequent runs. GPU work uses the RTX 6000 Ada UUID selected for the pilot. Check availability before running.

Synchronize from the local workstation.

```bash
cd ~/YOLO-3DPro
bash scripts/remote_sync.sh
```

On hydro1, activate the existing environment.

```bash
cd ~/YOLO-3DPro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate yolo-pro3d
export CUDA_VISIBLE_DEVICES=GPU-3d2f2676-1b1f-78e6-bbbd-e5c913375791
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Generate a new bounded development workload. The original 21-sample workload occupies about 2.4 MB, and the server had 111 GB free before this pilot. Storage grows with component count, points and samples. Estimate available space and the planned output before larger generation.

```bash
python scripts/generate_building_workloads.py --output-dir datasets/synthetic_buildings/core_example --floors 2 --scenes-per-split 1 --points-per-component 96 --min-points-per-component 48 --noise .005 --occlusion-fraction .3 --pose-rotation-degrees 20 --pose-translation .3
python scripts/validate_building_dataset.py --dataset datasets/synthetic_buildings/core_example --output results/core_example_dataset_validation.json
```

The generator constructs partial material geometry before sampling observations. Its clipping is a synthetic half-space observation model, not a sensor-visibility model. All three buildings share a procedural template. The validation checks labels, volume accounting, component identities, units, rigid transforms and building-ID split isolation. It does not validate physical realism, semantic or instance point annotations, or independent geometry templates.

Train perception from the preserved checkpoint on the small Phase 3 fixture.

```bash
python scripts/train_perception.py --manifest tests/fixtures/perception_scenes/train.json --device cuda:0 --epochs 6 --max-steps 112 --batch-size 2 --resume checkpoints/perception/phase3_original/checkpoint.pt --output-dir results/core_example_perception
```

`max-steps` is an absolute step limit when resuming. The fixture's two held-out scenes are reserved for testing in this example. This perception trainer saves its final checkpoint and logs losses. It does not yet implement validation-based selection, scheduling, clipping or GPU-memory logging.

Train the existing progress model on building components, initializing from the preserved Phase 5 checkpoint.

```bash
python scripts/train_building_progress.py --dataset datasets/synthetic_buildings/core_example --output-dir results/core_example_progress --device cuda:0 --epochs 5 --batch-size 16 --learning-rate 0.0001 --initialize checkpoints/learned_progress/phase5_original/model/best.pt
python scripts/train_building_progress.py --dataset datasets/synthetic_buildings/core_example --output-dir results/core_example_progress_resume --device cuda:0 --epochs 1 --batch-size 16 --resume results/core_example_progress/best.pt
```

The building trainer separates splits by building ID, checks supervision, records a dataset-content fingerprint, clips gradients, schedules learning rate, records peak allocated GPU memory, saves validation-selected checkpoints and reports component and complete-building metrics. A building prediction is available only when all its components have valid predictions. The first pilot's `progress/best.pt` was written before the fingerprint addition. Use `progress-v2/best.pt` for the validated resume path.

`scripts/train_staged.py --config CONFIG.yaml --report NEW_REPORT.json` executes named `perception`, `progress`, `alignment_validation` or `sddpm_calibration_diagnostic` stages in order. Each stage takes an `args` list of ordinary command-line arguments. The controller stops and records a nonzero exit. Alignment and SD-DPM remain analytical diagnostics and have no differentiable training stage. Adaptive fusion training is unavailable.
