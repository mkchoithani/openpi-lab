#!/usr/bin/env bash
# 10_base.sh — base layer for the openpi lab pod. Idempotent.
# Base image: nvidia/cuda:12.4.1-base-ubuntu22.04 (openpi is tested on Ubuntu 22.04 only).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
log(){ echo "[10_base] $(date +%T) $*"; }
. /etc/os-release
[ "$VERSION_ID" = "22.04" ] || { echo "ERROR: openpi is tested on Ubuntu 22.04; this is $PRETTY_NAME"; exit 1; }
command -v nvidia-smi >/dev/null || { echo "ERROR: no NVIDIA GPU"; exit 1; }
log "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"

apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  git git-lfs curl wget ca-certificates build-essential cmake pkg-config python3-dev python3-venv \
  ffmpeg unzip rsync iproute2 tmux htop nano less tree jq \
  libegl1 libgl1 libgles2 libglvnd0 libglx0 libegl1-mesa-dev libgles2-mesa-dev libosmesa6 \
  libglib2.0-0 libsm6 libxext6 libxrender1 \
  > /var/log/openpi-10_base.apt.log 2>&1 || { tail -30 /var/log/openpi-10_base.apt.log; exit 1; }
git lfs install --skip-smudge >/dev/null 2>&1 || true

# NVIDIA EGL vendor file: MuJoCo (LIBERO, ALOHA sim) renders headless through EGL on the GPU.
# The NVIDIA container runtime mounts libEGL_nvidia when NVIDIA_DRIVER_CAPABILITIES includes graphics.
mkdir -p /usr/share/glvnd/egl_vendor.d
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] || cat > /usr/share/glvnd/egl_vendor.d/10_nvidia.json <<'EOF'
{ "file_format_version" : "1.0.0", "ICD" : { "library_path" : "libEGL_nvidia.so.0" } }
EOF
ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 >/dev/null 2>&1 && log "NVIDIA EGL present" || log "WARNING: libEGL_nvidia missing (set NVIDIA_DRIVER_CAPABILITIES=all on the pod)"

# uv (Python package/venv manager used by openpi), installed from PyPI into its own venv
if ! command -v uv >/dev/null; then
  python3 -m venv /opt/uv-venv && /opt/uv-venv/bin/pip install -q uv && ln -sf /opt/uv-venv/bin/uv /usr/local/bin/uv
fi
log "uv $(uv --version | awk '{print $2}')"

cat > /etc/profile.d/50-openpi-lab.sh <<'EOF'
export OPENPI_LAB=/root/openpi_lab
export OPENPI_DIR=/root/openpi
export OPENPI_DATA_HOME=/root/.cache/openpi
export UV_CACHE_DIR=/root/.cache/uv
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PATH="$OPENPI_LAB/scripts:$PATH"
EOF
grep -q 50-openpi-lab /root/.bashrc 2>/dev/null || echo '. /etc/profile.d/50-openpi-lab.sh' >> /root/.bashrc
grep -q 00-runpod-env /root/.bashrc 2>/dev/null || echo '[ -f /etc/profile.d/00-runpod-env.sh ] && . /etc/profile.d/00-runpod-env.sh' >> /root/.bashrc
mkdir -p /root/openpi_lab
log "done"
