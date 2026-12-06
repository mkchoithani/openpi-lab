#!/usr/bin/env bash
# 30_sim_envs.sh — the two simulator client environments, per openpi's examples/*/README "Without Docker":
#   LIBERO   : Python 3.8 venv at examples/libero/.venv   (robosuite/MuJoCo, old torch cu113)
#   ALOHA sim: Python 3.10 venv at examples/aloha_sim/.venv (gym-aloha/MuJoCo)
# Both talk to the openpi policy server over a websocket (port 8000) via packages/openpi-client.
set -euo pipefail
. /etc/profile.d/50-openpi-lab.sh
log(){ echo "[30_sims] $(date +%T) $*"; }
cd "$OPENPI_DIR"

if [ ! -x examples/libero/.venv/bin/python ]; then
  log "LIBERO venv (Python 3.8)"
  uv venv --python 3.8 examples/libero/.venv
fi
(
  source examples/libero/.venv/bin/activate
  uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
     --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
  uv pip install -e packages/openpi-client
  uv pip install -e third_party/libero
)
# LIBERO asks interactively for a dataset path on first import; pre-write its config.
mkdir -p /root/.libero
[ -f /root/.libero/config.yaml ] || cat > /root/.libero/config.yaml <<EOF
benchmark_root: $OPENPI_DIR/third_party/libero/libero/libero
bddl_files: $OPENPI_DIR/third_party/libero/libero/libero/bddl_files
init_states: $OPENPI_DIR/third_party/libero/libero/libero/init_files
datasets: $OPENPI_DIR/third_party/libero/libero/datasets
assets: $OPENPI_DIR/third_party/libero/libero/libero/assets
EOF
PYTHONPATH=$OPENPI_DIR/third_party/libero examples/libero/.venv/bin/python -c "from libero.libero import benchmark; print('[30_sims] LIBERO suites:', list(benchmark.get_benchmark_dict().keys())[:6])"

if [ ! -x examples/aloha_sim/.venv/bin/python ]; then
  log "ALOHA sim venv (Python 3.10)"
  uv venv --python 3.10 examples/aloha_sim/.venv
fi
(
  source examples/aloha_sim/.venv/bin/activate
  uv pip sync examples/aloha_sim/requirements.txt
  uv pip install -e packages/openpi-client
)
examples/aloha_sim/.venv/bin/python -c "import gym_aloha, mujoco; print('[30_sims] gym_aloha ok, mujoco', mujoco.__version__)"
log "done"
