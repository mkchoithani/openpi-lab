#!/usr/bin/env bash
# A SMALL, cheap LoRA fine-tuning run so you can see every stage of training a pi model.
# It is NOT a useful model (real runs: 30,000 steps, hours on big GPUs). Ask before long runs.
#
#   finetune_lora_demo.sh [steps=200] [batch=16] [norm_frames=20000]
#
# Stages (each is explained in docs/04_finetuning.md):
#   1. dataset   physical-intelligence/libero (LeRobot format) downloads from Hugging Face on first use
#   2. norm stats compute_norm_stats.py: per-dimension mean/std of states and actions (here: a subset of frames)
#   3. training  train.py pi0_libero_low_mem_finetune: pi0 base weights + LoRA adapters, frozen backbone
#   4. checkpoint written to ~/openpi/checkpoints/pi0_libero_low_mem_finetune/<exp>/<step>
#   5. serve it  serve_policy.sh pi0_libero_low_mem_finetune <ckpt dir>  then eval_libero.sh
set -euo pipefail
. /etc/profile.d/50-openpi-lab.sh
# The dataset is ~35 GB in 1,699 files; Hugging Face rate-limits anonymous downloads (HTTP 429).
# Create a free HF account -> Settings -> Access Tokens (read), then on the pod: huggingface-cli login
# (or export HF_TOKEN=... in your own terminal). Never commit the token.
if [ -z "${HF_TOKEN:-}" ] && [ ! -f /root/.cache/huggingface/token ]; then
  echo "WARNING: no Hugging Face token; the 35 GB dataset download will likely hit HTTP 429 rate limits."
  echo "         Run: cd ~/openpi && uv run huggingface-cli login     (paste a read token)"
fi
STEPS=${1:-200}; BATCH=${2:-16}; FRAMES=${3:-20000}
CFG=pi0_libero_low_mem_finetune; EXP=lab_demo
OUT=$OPENPI_LAB/results/finetune; mkdir -p "$OUT"
serve_policy.sh stop >/dev/null 2>&1 || true      # training needs the whole GPU
cd "$OPENPI_DIR"
export HF_HOME=/root/.cache/huggingface
echo "[1+2] dataset + normalisation stats ($FRAMES frames)"; t=$(date +%s)
uv run scripts/compute_norm_stats.py --config-name $CFG --max-frames "$FRAMES" > "$OUT/norm_stats.log" 2>&1 \
  || { tail -4 "$OUT/norm_stats.log"; echo "norm stats failed (429 = add a Hugging Face token, see top of this script)"; exit 1; }
tail -3 "$OUT/norm_stats.log"
echo "    took $(( $(date +%s) - t ))s"
echo "[3] LoRA training: $STEPS steps, batch $BATCH"; t=$(date +%s)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py $CFG --exp-name=$EXP --overwrite \
  --num-train-steps "$STEPS" --batch-size "$BATCH" --log-interval 10 --save-interval "$STEPS" \
  --no-wandb-enabled 2>&1 | tee "$OUT/train.log" | grep -E "Step|loss|Saving|Error" --line-buffered
echo "    took $(( $(date +%s) - t ))s"
CK=$(ls -d checkpoints/$CFG/$EXP/* 2>/dev/null | sort -V | tail -1)
echo "[4] checkpoint: $OPENPI_DIR/$CK ($(du -sh "$CK" 2>/dev/null | cut -f1))"
python3 - "$OUT/train.log" <<'PY' | tee "$OUT/summary.md"
import re, sys
L = open(sys.argv[1]).read()
pts = re.findall(r"Step (\d+).*?loss=([0-9.]+)", L)
print("# LoRA fine-tuning demo (pi0_libero_low_mem_finetune)\n")
print("| step | loss |\n|---|---|")
for s, l in pts: print(f"| {s} | {l} |")
if len(pts) >= 2: print(f"\nloss {pts[0][1]} -> {pts[-1][1]} over {pts[-1][0]} steps")
PY
echo "[5] to try it: serve_policy.sh $CFG $OPENPI_DIR/$CK && eval_libero.sh libero_spatial 1  (expect a low success rate after so few steps)"
