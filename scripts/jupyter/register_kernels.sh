#!/usr/bin/env bash
set -euo pipefail
kernel_python="${YOLO_KERNEL_PYTHON:-$HOME/.local/share/yolo-pro3d-kernel/bin/python}"
"$kernel_python" -m ipykernel install --user --name yolo-pro3d --display-name 'Python (YOLO-Pro3D isolated kernel)'
