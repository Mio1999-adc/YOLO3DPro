# Preserved Phase 6 artifacts on hydro1

The source workload, pilot evaluation, Phase 3 run and Phase 5 run were present. Available disk space was 113 GB and the copied source runs totaled approximately 15 MB. Existing destination paths were checked before copying. Per-file sizes, modification timestamps and SHA-256 hashes are recorded in `~/YOLO-3DPro/artifacts/manifests/phase6_original.json`. Source and destination hashes were compared for every copied file.

| Original | Persistent destination |
| --- | --- |
| `/tmp/yolo-p6-building-run-sSbaDD/data/` | `~/YOLO-3DPro/datasets/synthetic_buildings/phase6_original/` |
| `/tmp/yolo-p6-building-run-sSbaDD/evaluation.json` | `~/YOLO-3DPro/results/phase6/original_pilot/evaluation.json` |
| `/tmp/yolo-p3-scenes-v3-final/` | `~/YOLO-3DPro/checkpoints/perception/phase3_original/` |
| `/tmp/yolo-p5-run-QXOK1L/` | `~/YOLO-3DPro/checkpoints/learned_progress/phase5_original/` |
| `~/YOLO-3DPro/notebooks/outputs/sddpm_debug.html` | Already persistent at the same path |

All 21 dataset manifest entries resolve to their JSON and NPZ files. Both checkpoint files were read successfully using the existing `yolo-pro3d` Python environment. Both Phase 3 and Phase 5 model instances were constructed from checkpoint configuration and their saved parameters loaded successfully. The Phase 5 copy includes its synthetic dataset, model, reports and resumed runs, preserving more than weights alone.

Routine `remote_sync.sh` excludes remote datasets, checkpoints, results, artifact manifests, environment directories, working notebooks and generated notebook outputs. It uses no deletion option. These directories remain on hydro1.

A later audit reverified all 732 recorded file hashes and loaded both models. Existing temporary Phase 4 controlled and autonomous output directories were additionally copied with matching hashes to `~/YOLO-3DPro/results/phase7/preexisting_inputs/controlled` and `~/YOLO-3DPro/results/phase7/preexisting_inputs/autonomous`.
