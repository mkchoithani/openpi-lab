# Start here: the openpi (π model) learning lab

A disposable GPU machine on Runpod with Physical Intelligence's **openpi** and two robot simulators,
**LIBERO** (one arm, 40 everyday tasks) and **ALOHA sim** (two arms, cube transfer). Separate from the ROS 2
robotics lab on purpose.

## How it fits together
```
Mac ── VS Code Remote-SSH / ssh pi-gpu ──▶ Runpod GPU pod (Ubuntu 22.04, A40 48 GB or similar)
                                           ├── ~/openpi                 Physical Intelligence code, pinned commit, Python 3.11 + JAX
                                           │     └── policy server  :8000   ← the "brain" (π0.5 or π0 on the GPU)
                                           ├── examples/libero/.venv    Python 3.8 LIBERO simulator client
                                           ├── examples/aloha_sim/.venv Python 3.10 ALOHA simulator client
                                           └── ~/openpi_lab             this folder: scripts, docs, results (synced with your Mac)
```

## Your first hour (run these yourself in the VS Code terminal on the pod)
| Step | Command | What you learn |
|---|---|---|
| 1 | `check_openpi_lab.sh` | everything installed: GPU, EGL, openpi, both simulators |
| 2 | `serve_policy.sh libero` | start the π0.5 "brain"; watch `results/server.log` (first time downloads 12 GB) |
| 3 | `eval_libero.sh libero_spatial 2` | the arm does 10 tasks x 2 tries; videos in `results/libero/libero_spatial/videos/` |
| 4 | open a video in VS Code (right-click → Download, or the Mac copy after "save") | what success and failure look like |
| 5 | `serve_policy.sh aloha_sim` then `cd ~/openpi && examples/aloha_sim/.venv/bin/python ~/openpi_lab/scripts/aloha_sim_eval.py --episodes 5` | π0 controlling two arms (14 joints) |
| 6 | `serve_policy.sh stop`; `cd ~/openpi && uv run python ~/openpi_lab/scripts/inference_walkthrough.py --config pi05_libero` | open the box: inputs, outputs, timing, parameter counts |
| 7 | read `docs/02_how_pi_models_work.md` with the walkthrough output next to it | the architecture, step by step |
| 8 | `finetune_lora_demo.sh 200` | every stage of fine-tuning, small and cheap |

Then: `docs/05_learning_path.md` (exercises), `docs/03_running_simulations.md`, `docs/04_finetuning.md`, `docs/06_troubleshooting.md`.

## Daily use (ask Claude)
- **"start my openpi lab"**: creates the pod and installs everything (~5–10 min, ~$0.35–0.60/hr).
- **"save my openpi lab"**: copies `~/openpi_lab` (results, videos, notes) back to your Mac and commits.
- **"save and destroy my openpi lab"**: save + terminate: $0 afterwards.
