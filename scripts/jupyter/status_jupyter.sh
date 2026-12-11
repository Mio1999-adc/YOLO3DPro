#!/usr/bin/env bash
set -euo pipefail
state_dir="$HOME/.local/state/yolo-pro3d-jupyter"
if [[ -f "$state_dir/pid" ]] && kill -0 "$(cat "$state_dir/pid")" 2>/dev/null; then
  printf 'Managed Jupyter process is running.\n'
else
  printf 'Managed Jupyter process is not running.\n'
  exit 1
fi
