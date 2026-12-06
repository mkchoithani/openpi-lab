#!/usr/bin/env bash
# pilab.sh — Mac-side controller for the disposable openpi (pi-model) learning lab.
#
#   pilab.sh connect <ip> <port>     write ~/.ssh/config entry "pi-gpu" and wait for SSH
#   pilab.sh provision               install base + openpi + LIBERO/ALOHA sim envs, push ~/openpi_lab, run checks
#   pilab.sh push                    copy ~/openpi_lab (your notes/scripts) Mac -> pod
#   pilab.sh save                    copy ~/openpi_lab pod -> Mac (videos, results, notes; no checkpoints) + git commit
#   pilab.sh verify                  run ~/openpi_lab/scripts/check_openpi_lab.sh on the pod
# Pod creation/termination: ask Claude ("start my openpi lab" / "save and destroy my openpi lab"),
# which uses the Runpod MCP. Settings: OPENPI_REF (openpi commit to install; default = tested pin).
set -euo pipefail
SKILL=$(cd "$(dirname "$0")/.." && pwd)
LAB=${OPENPI_LAB_DIR:-$HOME/openpi_lab}
H=pi-gpu
SSH="ssh -o ClearAllForwardings=yes -o BatchMode=yes -o ConnectTimeout=20"
EX=(--exclude .venv/ --exclude __pycache__/ --exclude '*.pyc' --exclude .git/ --exclude checkpoints/ --exclude cache/)
die(){ echo "ERROR: $*" >&2; exit 1; }
PIN=$(cat "$SKILL/pod/OPENPI_PIN" 2>/dev/null || echo main)

cmd_connect(){ python3 "$SKILL/bin/lab-ssh-config.py" "$H" "$1" "$2" 5903
  for i in $(seq 1 30); do $SSH "$H" true 2>/dev/null && { echo "SSH OK: $H"; return; }; sleep 5; done; die "SSH to $H not reachable"; }
cmd_push(){ rsync -azu -e "$SSH" "${EX[@]}" "$LAB/" "$H:/root/openpi_lab/"; echo "pushed $LAB -> $H"; }
cmd_save(){ rsync -azu -e "$SSH" "${EX[@]}" "$H:/root/openpi_lab/" "$LAB/"
  (cd "$LAB" && git add -A && if git diff --cached --quiet; then echo "save: no changes"; else git commit -qm "openpi lab save $(date +%F_%T)" && echo "saved + committed ($(git log -1 --format=%h))"; fi); }
cmd_verify(){ $SSH "$H" 'bash -lc "bash ~/openpi_lab/scripts/check_openpi_lab.sh"' || true; }
cmd_provision(){
  $SSH "$H" 'mkdir -p /root/openpi-setup'; scp -q -o ClearAllForwardings=yes "$SKILL"/pod/*.sh "$H:/root/openpi-setup/"
  echo "[1/4] base";              $SSH "$H" 'bash /root/openpi-setup/10_base.sh' | tail -3
  echo "[2/4] openpi @ $PIN";     $SSH "$H" "OPENPI_REF=$PIN bash /root/openpi-setup/20_openpi.sh" | grep -E '^\[20_openpi\]'
  echo "[3/4] LIBERO + ALOHA sim"; $SSH "$H" 'bash /root/openpi-setup/30_sim_envs.sh' | grep -E '^\[30_sims\]'
  echo "[4/4] push + verify";     cmd_push; cmd_verify
  echo; echo "Ready. VS Code: Remote-SSH -> $H, open /root/openpi_lab. Start with docs/01_start_here.md"; }

c=${1:-}; shift || true
case "$c" in connect) cmd_connect "$@";; provision) cmd_provision;; push) cmd_push;; save) cmd_save;; verify) cmd_verify;;
  *) sed -n '2,13p' "$0"; exit 1;; esac
