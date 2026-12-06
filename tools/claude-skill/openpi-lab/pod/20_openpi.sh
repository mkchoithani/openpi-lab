#!/usr/bin/env bash
# 20_openpi.sh — clone and install openpi (Physical Intelligence) exactly as its README says:
#   git clone --recurse-submodules ... ; GIT_LFS_SKIP_SMUDGE=1 uv sync ; GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
# OPENPI_REF pins the commit so everyone on the team runs the same code (default: the tested commit).
set -euo pipefail
. /etc/profile.d/50-openpi-lab.sh
log(){ echo "[20_openpi] $(date +%T) $*"; }
REF=${OPENPI_REF:-$(cat "$(dirname "$0")/OPENPI_PIN" 2>/dev/null || echo main)}
if [ ! -d "$OPENPI_DIR/.git" ]; then
  log "cloning openpi"
  git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git "$OPENPI_DIR"
fi
cd "$OPENPI_DIR"
if [ "$REF" != "PINNED_COMMIT" ] && [ "$REF" != "main" ]; then
  git fetch -q origin && git checkout -q "$REF" && git submodule update --init --recursive -q
fi
log "openpi at $(git rev-parse --short HEAD) ($(git log -1 --format=%cd --date=short))"
git submodule update --init --recursive -q
log "uv sync (JAX + model code; several minutes)"
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv run python -c "import jax, openpi; print('[20_openpi] jax', jax.__version__, 'devices', jax.devices())"
log "done"
