#!/usr/bin/env bash
# Run ON the RunPod pod, once per new pod: builds .venv in the synced repo and checks the GPU.
#
#   bash scripts/runpod/setup_pod.sh
#
# Installs the same package versions as requirements.txt (Python 3.12, torch CUDA 13.0, same build as the laptop),
# into <repo>/.venv, so experiment train.sh files (PY=.venv/bin/python) work unchanged.
# If the repo sits on the pod volume (/workspace), the venv survives pod stop/start.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
CUDA_DRIVER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p')"
echo "driver supports CUDA $CUDA_DRIVER (torch build needs >= 13.0)"

# libegl1/libgl1: `import mujoco` loads an EGL/OpenGL context when MUJOCO_GL=egl
# (set on many GPU images) and crashes without these libraries.
if ! command -v rsync >/dev/null || ! command -v tmux >/dev/null || ! ldconfig -p | grep -q libEGL.so.1; then
  # Not silenced: with -qq this step printed nothing for minutes and looked hung (2026-11-23).
  echo "installing rsync tmux libegl1 libgl1 with apt (can take a few minutes)"
  apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y rsync tmux libegl1 libgl1
fi

# Standalone uv binary: works whether or not a venv is activated (uv venvs have no pip).
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
fi
UV="uv pip install --python .venv/bin/python"
$UV torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
$UV -r requirements.txt
$UV -e .
# On fresh pods (2026-11-18, 2026-12-01) the mujoco package arrived without libmujoco.so and `import mujoco`
# failed; installing that one package again fixed it.
.venv/bin/python -c "import mujoco" 2>/dev/null || $UV --reinstall-package mujoco mujoco==3.10.0

.venv/bin/python - <<'EOF'
import torch, mujoco, mujoco_warp, mjlab, rsl_rl  # noqa: F401
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu ok:", torch.cuda.is_available())
print("mujoco", mujoco.__version__, "| mjlab import ok")
assert torch.cuda.is_available(), "torch cannot see the GPU"
EOF
echo "setup done. Run tests: .venv/bin/python -m unittest tests.test_stability"
