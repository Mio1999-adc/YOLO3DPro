#!/usr/bin/env bash
set -euo pipefail
kernel_python="${YOLO_KERNEL_PYTHON:-$HOME/.local/share/yolo-pro3d-kernel/bin/python}"
"$HOME/miniconda3/bin/jupyter" --version
"$kernel_python" -c 'import sys, torch, ipykernel; print("kernel:", sys.executable, "torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "ipykernel:", ipykernel.__version__)'
