# BuildingNet perception pilot

The preparation script reads the released OBJ mesh, point samples, face-to-component mapping and annotations through the existing BuildingNet reader. It preserves the official partition, source building ID and point component IDs. Unsupported semantic classes are masked. Instance IDs represent source mesh components, rather than independently verified construction instances. Detection prisms are fitted to sampled component points, and annotations are marked incomplete because small, unsupported and unsampled components can be absent. Incomplete detection annotations do not establish background or a meaningful precision score.

The released coordinates are recorded as `normalized`. Their physical scale and the release's complete normalization procedure have not been established. These manifests support perception in their declared frame. They do not establish a normalized solid-volume completion protocol or ground-truth construction progress.

On a machine with the project dependencies and the extracted release, create the actual three-building pilot from the project root:

```bash
python scripts/prepare_buildingnet_perception.py \
  --dataset-root datasets/BuildingNet_v1 \
  --output-dir datasets/processed/buildingnet/perception_pilot_rgb_20261212 \
  --train-id COMMERCIALoffice_building_mesh1861 \
  --validation-id RESIDENTIALhouse_mesh8452 \
  --test-id COMMERCIALhotel_building_mesh0162 \
  --point-budget 2048 --seed 42
```

Use `--help` for sampling and box limits. Additional IDs may be supplied by repeating each split argument. The source archive and generated datasets are excluded from GitHub. Output directories are local to the machine where the command runs.

On hydro1, use its existing `yolo-pro3d` interpreter and an available GPU:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=GPU-3d2f2676-1b1f-78e6-bbbd-e5c913375791
PYTHON="$HOME/miniconda3/envs/yolo-pro3d/bin/python"
PILOT=datasets/processed/buildingnet/perception_pilot_rgb_20261212
"$PYTHON" scripts/train_perception.py --config configs/buildingnet_perception.yaml \
  --dataset-config configs/buildingnet_dataset.yaml --manifest "$PILOT/train_manifest.json" \
  --validation-manifest "$PILOT/validation_manifest.json" --device cuda:0 \
  --batch-size 1 --epochs 2 --max-steps 2 --fallback-distance .04 \
  --output-dir results/buildingnet-perception-smoke-v3-20261212
"$PYTHON" scripts/evaluate_perception.py \
  --checkpoint results/buildingnet-perception-smoke-v3-20261212/checkpoint.pt \
  --dataset-config configs/buildingnet_dataset.yaml --manifest "$PILOT/test_manifest.json" \
  --device cuda:0 --confidence-threshold .5 --grouping-radius .04 \
  --output-report results/buildingnet-perception-evaluation-v3-20261212.json
"$PYTHON" scripts/infer_perception.py \
  --checkpoint results/buildingnet-perception-smoke-v3-20261212/checkpoint.pt \
  --dataset-config configs/buildingnet_dataset.yaml --manifest "$PILOT/test_manifest.json" \
  --device cuda:0 --confidence-threshold .5 --grouping-radius .04 \
  --output-dir results/buildingnet-perception-infer-v3-20261212
```

The checkpoint stores unit and voxel size to catch an incompatible input geometry configuration. Older checkpoints remain loadable without that check. These commands run only two training steps and are compatibility checks, not a benchmark of model quality.

The geometry inspection script reads original OBJ component face ranges and records per-component topology and volume validity. It reports both original geometry and an independently inspected copy after vertex merging and removal of unreferenced vertices. No repaired mesh replaces the source. The three pilot buildings had no valid source solids by this check. Eleven components in the validation building met its solid checks after the recorded repair, mostly unsupported categories. A valid mesh alone does not prove consistent building-wide normalization or justify completion labels.

```bash
python scripts/profile_buildingnet_geometry.py --dataset-root datasets/BuildingNet_v1 \
  --building-id COMMERCIALoffice_building_mesh1861 \
  --building-id RESIDENTIALhouse_mesh8452 --building-id COMMERCIALhotel_building_mesh0162 \
  --output datasets/processed/buildingnet/perception_pilot_rgb_20261212/geometry_report.json
```

## JupyterHub transfer

The JupyterHub path `/home/jovyan/YOLO-Pro3D/YOLO3DPro` may be in a separate filesystem. In a JupyterHub terminal first inspect `pwd`, `hostname`, and `ls -ld /home/jovyan/YOLO-Pro3D/YOLO3DPro/datasets`. Check whether the pilot is already visible with `ls /home/jovyan/YOLO-Pro3D/YOLO3DPro/datasets/processed/buildingnet/perception_pilot_rgb_20261212`.

If the JupyterHub pod can SSH to hydro1 and the user has access, run these commands in the JupyterHub terminal. They update source without deleting existing notebooks, datasets or checkpoints, and copy only the prepared pilot data. Adapt the SSH hostname to the authorized connection if `hydro1` is unavailable.

```bash
cd /home/jovyan/YOLO-Pro3D/YOLO3DPro
rsync -av --ignore-existing --exclude='.git/' --exclude='/datasets/' --exclude='/results/' \
  --exclude='/notebooks/working/' --exclude='/notebooks/outputs/' \
  lan@203.249.90.3:~/YOLO-3DPro/ ./
mkdir -p datasets/processed/buildingnet
rsync -av --ignore-existing \
  lan@203.249.90.3:~/YOLO-3DPro/datasets/processed/buildingnet/perception_pilot_rgb_20261212/ \
  datasets/processed/buildingnet/perception_pilot_rgb_20261212/
```

`--ignore-existing` protects local changes and means existing files will not be updated. Inspect and reconcile them before using new code. If pod-to-server SSH is unavailable, use an authorized persistent volume or a workstation-mediated transfer. Notebook 09 includes a cell that reads the test manifest, in addition to its earlier dataset inspection cells.
