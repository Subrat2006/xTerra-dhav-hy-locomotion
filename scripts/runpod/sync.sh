#!/usr/bin/env bash
# Run on YOUR machine: copy the repo to a RunPod pod, or pull its training logs back.
#
#   scripts/runpod/sync.sh push <pod_ip> <ssh_port>   # code + submission + analysis -> pod
#   scripts/runpod/sync.sh pull <pod_ip> <ssh_port>   # pod logs/ and analysis/ -> here
#
# Needs the pod's "SSH over exposed TCP" address (public IP + the port mapped to 22),
# shown under Connect in the RunPod console; the ssh.runpod.io proxy cannot rsync.
# SSH_KEY=~/.ssh/id_ed25519 by default. REMOTE_DIR=/workspace/xterra by default
# (the pod volume, which survives a pod stop). Pull never deletes local files and
# never overwrites a local analysis file that is newer than the pod's copy.
set -euo pipefail

usage() { sed -n '2,12p' "$0"; exit 1; }
[[ $# -eq 3 ]] || usage
MODE="$1"; HOST="$2"; PORT="$3"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_DIR="${REMOTE_DIR:-/workspace/xterra}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH="ssh -p $PORT -i $SSH_KEY -o StrictHostKeyChecking=accept-new"

case "$MODE" in
  push)
    $SSH "root@$HOST" "mkdir -p $REMOTE_DIR"
    # Local .venv, logs and large stray files stay here; the pod builds its own .venv.
    rsync -az --info=progress2 -e "$SSH" \
      --exclude .venv --exclude logs --exclude '*.egg-info' --exclude __pycache__ \
      --exclude '*.zip' --exclude '*.pdf' --exclude /os --exclude /sys \
      --exclude MUJOCO_LOG.TXT \
      "$REPO/" "root@$HOST:$REMOTE_DIR/"
    ;;
  pull)
    rsync -az --info=progress2 -e "$SSH" "root@$HOST:$REMOTE_DIR/logs/" "$REPO/logs/"
    # --update keeps local files that are newer (e.g. README conclusions edited here).
    rsync -az --update -e "$SSH" "root@$HOST:$REMOTE_DIR/analysis/" "$REPO/analysis/"
    ;;
  *) usage ;;
esac
