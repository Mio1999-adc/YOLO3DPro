# Reproducibility records

The preserved source-run inventory and SHA-256 file manifest are documented in `artifact_registry.md`. The remote source repository is synchronized using `scripts/remote_sync.sh`, which excludes datasets, checkpoints, results, artifact manifests and remote working notebooks. Existing checkpoints are kept under `~/YOLO-3DPro/checkpoints`, and the original building workload is under `~/YOLO-3DPro/datasets/synthetic_buildings/phase6_original` on hydro1. The Phase 7 pilot outputs are recorded in `phase7_completion_report.md`.

The existing notebook setup, remote environment and kernel are documented in `jupyter_setup.md`. Exact historical results and incomplete gates are recorded in the phase reports. No publication-scale reproducibility package has been validated yet.
