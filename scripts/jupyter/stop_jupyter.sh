#!/usr/bin/env bash
set -euo pipefail
state_dir="$HOME/.local/state/yolo-pro3d-jupyter"
pid="$(cat "$state_dir/pid")"
instance="$(cat "$state_dir/instance")"
if [[ ! -r "/proc/$pid/environ" ]] || ! tr '\0' '\n' < "/proc/$pid/environ" | grep -Fxq "YOLO_PRO3D_JUPYTER_INSTANCE=$instance"; then
  printf 'Managed process identity could not be verified.\n' >&2
  exit 1
fi
kill "$pid"
rm -f "$state_dir/pid" "$state_dir/instance"
printf 'Stopped the verified managed server.\n'
