# YOLO-Pro3D development guide

## Development environment

| Item | Setup |
| --- | --- |
| Local workstation | Ubuntu desktop with VS Code and Codex |
| GPU server | `hydro1` running CentOS 7 |
| Remote project directory | `~/YOLO-3DPro/` |
| Remote Conda environment | `yolo-pro3d` |
| Server GPUs | 2 × NVIDIA RTX 3090 and 1 × NVIDIA RTX 6000 Ada |
| Model stack | PyTorch with CUDA and `spconv` |
| Geometry processing | NumPy, SciPy, and Trimesh |

Do not use Open3D.

## Development workflow

1. Maintain all source code in the local repository. Make source changes locally, then synchronize code to `hydro1` with `rsync`. The repository contains `scripts/remote_sync.sh`. Verify its destination is `hydro1` before invoking it.
2. Keep datasets, checkpoints, and large outputs on the remote server. Exclude these from code synchronization and preserve the remote copies.
3. Run GPU training and GPU tests only on `hydro1` in the `yolo-pro3d` Conda environment. Use `scripts/gpu_smoke_test.py` for a short CUDA and `spconv` check. The local `scripts/check_environment.py` reports Python and package availability without running GPU work.
4. Get explicit approval before starting any long-running GPU experiment. Never terminate another user's GPU processes.
5. Never modify system CUDA, NVIDIA drivers, glibc, or any existing Conda environment, including `yolo-pro3d`.

## Implementation guidelines

- Build modular, testable Python components. Put model code in `models/`, experiment configuration in `configs/`, and automated tests in `tests/`.
- Implement sparse 3D convolutions through `spconv`. Before constructing a sparse tensor, ensure its coordinates and features reside on the same CUDA device.
- Keep preparation work scoped to the repository scaffold and development checks. Leave the full model for the implementation phase.
