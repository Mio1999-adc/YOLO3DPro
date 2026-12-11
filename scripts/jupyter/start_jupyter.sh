#!/usr/bin/env bash
set -euo pipefail
state_dir="$HOME/.local/state/yolo-pro3d-jupyter"
mkdir -p "$state_dir"
umask 077
if [[ -f "$state_dir/pid" ]] && kill -0 "$(cat "$state_dir/pid")" 2>/dev/null; then
  printf 'Managed server is already running.\n'
  exit 1
fi
port="${YOLO_JUPYTER_PORT:-8888}"
server="${YOLO_JUPYTER_BIN:-$HOME/miniconda3/bin/jupyter}"
instance="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
printf '%s' "$instance" > "$state_dir/instance"
YOLO_PRO3D_JUPYTER_INSTANCE="$instance" nohup "$server" lab --no-browser --ip=127.0.0.1 \
  --port="$port" --ServerApp.port_retries=0 --ServerApp.root_dir="$HOME/YOLO-3DPro" \
  > "$state_dir/server.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$state_dir/pid"
sleep 3
if ! kill -0 "$pid" 2>/dev/null; then
  rm -f "$state_dir/pid" "$state_dir/instance"
  printf 'Server failed to start. Inspect the private log in %s.\n' "$state_dir" >&2
  exit 1
fi
printf 'Started managed JupyterLab on remote loopback port %s.\n' "$port"
