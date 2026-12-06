#!/usr/bin/env bash
# Verify the openpi lab: PASS / FAIL / NOT INSTALLED per component, from real checks.
#   check_openpi_lab.sh          quick (~1 min, no GPU model load)
#   check_openpi_lab.sh --full   + serve pi05_libero and run 1 LIBERO episode, serve pi0_aloha_sim and run 1 ALOHA episode
set -u
. /etc/profile.d/50-openpi-lab.sh
OUT=$OPENPI_LAB/results/checks; mkdir -p "$OUT"; R=$OUT/check_$(date +%Y%m%d_%H%M%S).txt
exec > >(tee "$R") 2>&1
P=0; F=0; N=0
row(){ printf '%-14s %-28s %s\n' "$1" "$2" "$3"; case $1 in PASS) P=$((P+1));; FAIL) F=$((F+1));; *) N=$((N+1));; esac; }
echo "openpi lab check — $(date -u +%FT%TZ)"; echo "=========================================================================="
. /etc/os-release; [ "$VERSION_ID" = 22.04 ] && row PASS "Ubuntu" "$PRETTY_NAME" || row FAIL "Ubuntu" "$PRETTY_NAME (openpi is tested on 22.04)"
G=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)
[ -n "$G" ] && row PASS "GPU" "$G" || row FAIL "GPU" "nvidia-smi failed"
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
[ "${MEM:-0}" -ge 22500 ] && row PASS "GPU memory for LoRA" "${MEM} MiB (> 22.5 GB needed for LoRA, > 8 GB for inference)" || row FAIL "GPU memory for LoRA" "${MEM:-?} MiB"
ls /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0 >/dev/null 2>&1 && row PASS "NVIDIA EGL (MuJoCo)" "headless GPU rendering available" || row FAIL "NVIDIA EGL (MuJoCo)" "set NVIDIA_DRIVER_CAPABILITIES=all"
if [ -d "$OPENPI_DIR/.git" ]; then
  row PASS "openpi repo" "$(cd $OPENPI_DIR && git rev-parse --short HEAD) ($(cd $OPENPI_DIR && git log -1 --format=%cd --date=short))"
  J=$(cd $OPENPI_DIR && uv run python -c "import jax,openpi;print(jax.__version__, jax.devices()[0].platform)" 2>/dev/null | tail -1)
  echo "$J" | grep -q gpu && row PASS "openpi env (JAX)" "jax $J" || row FAIL "openpi env (JAX)" "${J:-import failed}"
else row "NOT INSTALLED" "openpi repo" "-"; fi
L=$(cd $OPENPI_DIR 2>/dev/null && PYTHONPATH=third_party/libero examples/libero/.venv/bin/python -c "from libero.libero import benchmark;print(len(benchmark.get_benchmark_dict()))" 2>/dev/null | tail -1)
[ -n "$L" ] && row PASS "LIBERO env (py3.8)" "$L task suites" || row "NOT INSTALLED" "LIBERO env (py3.8)" "-"
A=$(cd $OPENPI_DIR 2>/dev/null && MUJOCO_GL=egl examples/aloha_sim/.venv/bin/python -c "import gymnasium as g,gym_aloha;e=g.make('gym_aloha/AlohaTransferCube-v0',obs_type='pixels_agent_pos');o,_=e.reset(seed=0);print(o['pixels']['top'].shape)" 2>/dev/null | tail -1)
[ -n "$A" ] && row PASS "ALOHA sim env (py3.10)" "TransferCube renders $A via EGL" || row "NOT INSTALLED" "ALOHA sim env (py3.10)" "-"
for c in pi05_libero pi0_aloha_sim; do
  [ -d "$OPENPI_DATA_HOME/openpi-assets/checkpoints/$c" ] && row PASS "checkpoint $c" "$(du -sh $OPENPI_DATA_HOME/openpi-assets/checkpoints/$c | cut -f1) cached" || row "NOT INSTALLED" "checkpoint $c" "downloads on first serve"
done
if [ "${1:-}" = --full ]; then
  echo "--------------------------------------------------------------------------"
  serve_policy.sh libero >/dev/null && eval_libero.sh libero_spatial 1 >/dev/null 2>&1
  S=$(grep -o "Total success rate: [0-9.]*" $OPENPI_LAB/results/libero/libero_spatial/eval.log | tail -1)
  [ -n "$S" ] && row PASS "LIBERO rollout (pi0.5)" "libero_spatial x1/task: $S" || row FAIL "LIBERO rollout (pi0.5)" "see results/libero/libero_spatial/eval.log"
  serve_policy.sh aloha_sim >/dev/null && (cd $OPENPI_DIR && examples/aloha_sim/.venv/bin/python $OPENPI_LAB/scripts/aloha_sim_eval.py --episodes 2 >/dev/null 2>&1)
  S=$(grep -o "Success rate: [0-9]*%" $OPENPI_LAB/results/aloha_sim/summary_300steps.md 2>/dev/null)
  [ -n "$S" ] && row PASS "ALOHA rollout (pi0)" "TransferCube x2: $S" || row FAIL "ALOHA rollout (pi0)" "see results/aloha_sim"
  serve_policy.sh stop >/dev/null
fi
echo "=========================================================================="
echo "SUMMARY: $P PASS, $F FAIL, $N NOT INSTALLED   (report: $R)"
exit $F
