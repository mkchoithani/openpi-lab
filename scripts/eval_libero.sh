#!/usr/bin/env bash
# Evaluate pi0.5 on a LIBERO task suite in simulation and summarise the success rate.
#   eval_libero.sh [suite] [trials_per_task]
#   suite: libero_spatial (default) | libero_object | libero_goal | libero_10 | libero_90
#   trials_per_task: default 5 (the paper-style evaluation uses 50; 10 tasks x 50 = 500 episodes, ~1-2 h)
# Videos: results/libero/<suite>/videos/rollout_<task>_<success|failure>.mp4   Log: results/libero/<suite>/eval.log
set -euo pipefail
. /etc/profile.d/50-openpi-lab.sh
SUITE=${1:-libero_spatial}; TRIALS=${2:-5}
OUT=$OPENPI_LAB/results/libero/$SUITE; mkdir -p "$OUT/videos"
(echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null || serve_policy.sh libero
cd "$OPENPI_DIR"
source examples/libero/.venv/bin/activate
export PYTHONPATH=${PYTHONPATH:-}:$OPENPI_DIR/third_party/libero
echo "LIBERO $SUITE, $TRIALS trials per task -> $OUT"
python examples/libero/main.py --args.task-suite-name "$SUITE" --args.num-trials-per-task "$TRIALS" \
  --args.video-out-path "$OUT/videos" 2>&1 | tee "$OUT/eval.log" | grep -E "Task:|Success:|success rate|Total episodes" --line-buffered
python - "$OUT/eval.log" "$SUITE" "$TRIALS" <<'PY' | tee "$OUT/summary.md"
import re, sys
log, suite, trials = open(sys.argv[1]).read(), sys.argv[2], sys.argv[3]
tasks = re.findall(r"Task: (.+)", log); rates = re.findall(r"Current task success rate: ([0-9.]+)", log)
total = re.findall(r"Total success rate: ([0-9.]+)", log); eps = re.findall(r"Total episodes: (\d+)", log)
print(f"# LIBERO {suite}: pi0.5 (pi05_libero), {trials} trials/task\n")
print("| task | success rate |\n|---|---|")
for t, r in zip(tasks[::int(trials)] if tasks else [], rates):
    print(f"| {t} | {float(r)*100:.0f}% |")
print(f"\n**Total: {float(total[-1])*100:.1f}% over {eps[-1]} episodes**" if total else "\n(no total: run incomplete)")
print("\nReference (openpi README): pi0.5 @30k on libero_spatial 98.8%, object 98.2%, goal 98.0%, libero_10 92.4%")
PY
