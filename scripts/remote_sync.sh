#!/usr/bin/env bash
set -euo pipefail

LOCAL_DIR="$HOME/YOLO-3DPro/"
REMOTE_DIR="lan@203.249.90.3:~/YOLO-3DPro/"

rsync -av \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='.codex/' \
  --exclude='.agents/' \
  --exclude='.aws/' \
  --exclude='.env' \
  --exclude='.env.*' \
  --exclude='*.pem' \
  --exclude='*.key' \
  --exclude='data/' \
  --exclude='/datasets/' \
  --exclude='outputs/' \
  --exclude='/notebooks/working/' \
  --exclude='/notebooks/outputs/' \
  --exclude='runs/' \
  --exclude='/results/' \
  --exclude='/artifacts/' \
  --exclude='/environments/' \
  --exclude='checkpoints/' \
  --exclude='logs/' \
  --exclude='*.log' \
  --exclude='*.pt' \
  --exclude='*.pth' \
  --exclude='*.ckpt' \
  "$LOCAL_DIR" \
  "$REMOTE_DIR"
