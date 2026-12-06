#!/usr/bin/env bash
# Start the openpi policy server (the "brain") in the background and wait until it listens on :8000.
#   serve_policy.sh libero                 -> pi0.5 fine-tuned on LIBERO  (config pi05_libero)
#   serve_policy.sh aloha_sim              -> pi0 fine-tuned on ALOHA sim (config pi0_aloha_sim)
#   serve_policy.sh <config> <ckpt_dir>    -> any config/checkpoint, e.g. your own fine-tune
#   serve_policy.sh stop
# Log: /root/openpi_lab/results/server.log. Checkpoints download once to $OPENPI_DATA_HOME (~/.cache/openpi).
set -euo pipefail
. /etc/profile.d/50-openpi-lab.sh
LOG=$OPENPI_LAB/results/server.log; mkdir -p "$(dirname "$LOG")"
stop(){ for p in $(pgrep -f '[s]erve_policy.py'); do kill "$p"; done; sleep 2; }
case "${1:-}" in
  stop) stop; echo "server stopped"; exit 0;;
  libero)    ARGS=(--env LIBERO);;
  aloha_sim) ARGS=(--env ALOHA_SIM);;
  "") echo "usage: serve_policy.sh libero|aloha_sim|<config> <checkpoint_dir>|stop"; exit 1;;
  *) [ $# -ge 2 ] || { echo "usage: serve_policy.sh <config> <checkpoint_dir>"; exit 1; }
     ARGS=(policy:checkpoint --policy.config="$1" --policy.dir="$2");;
esac
stop
cd "$OPENPI_DIR"
echo "starting: uv run scripts/serve_policy.py ${ARGS[*]}"
nohup uv run scripts/serve_policy.py "${ARGS[@]}" > "$LOG" 2>&1 &
for i in $(seq 1 180); do
  if (echo > /dev/tcp/127.0.0.1/8000) 2>/dev/null; then echo "policy server ready on :8000 (log: $LOG)"; exit 0; fi
  if ! pgrep -f '[s]erve_policy.py' >/dev/null; then echo "server exited:"; tail -20 "$LOG"; exit 1; fi
  sleep 5
done
echo "server not ready after 15 min (first run downloads the checkpoint):"; tail -5 "$LOG"; exit 1
