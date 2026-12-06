---
name: openpi-lab
description: Start, save, verify or destroy the disposable openpi (Physical Intelligence π0 / π0.5 / π0-FAST) learning lab on a Runpod GPU, with the LIBERO and ALOHA-sim simulators. Use when the user says "start my openpi lab", "start my pi lab", "save/destroy my openpi lab", wants to run or evaluate π models, run LIBERO/ALOHA sim, or LoRA fine-tune a π model. Separate from the ROS 2 robotics-lab.
---

# openpi learning lab (disposable)

- **Model:** a GPU pod is created per session and **terminated** at the end ($0 idle).
- **Your work:** lives on the Mac in `~/openpi_lab` (git): scripts, docs, notes, results summaries and small videos.
- **openpi itself:** cloned fresh at the **pinned commit** in `pod/OPENPI_PIN` (tested: `215abfb`, 2026-08-24).
- **Verified 2026-12-06:** A40 48 GB, driver 595.112.07, Ubuntu 22.04. Install ≈ 2 min; π0.5 LIBERO checkpoint 12 GB (download ≈ 3 min).

The user wants to **master** π models and hand this to a team: explain, give commands, and let them run the exercises (docs/05_learning_path.md).

## Files
- `bin/pilab.sh`: Mac-side `connect | provision | push | save | verify`.
- `bin/lab-ssh-config.py`: writes `Host pi-gpu` in `~/.ssh/config` (VNC forward 5903, unused by default).
- `pod/10_base.sh`: Ubuntu 22.04 check, apt deps, NVIDIA EGL vendor file, uv.
- `pod/20_openpi.sh`: clones openpi with `--recurse-submodules`, checks out `OPENPI_PIN`, runs `GIT_LFS_SKIP_SMUDGE=1 uv sync` (Python 3.11, JAX 0.5.3).
- `pod/30_sim_envs.sh`: LIBERO venv (Python 3.8, torch cu113) and ALOHA venv (Python 3.10), exactly as openpi's examples READMEs; pre-writes `~/.libero/config.yaml`.
- Lab repo `~/openpi_lab`:
  - `scripts/`: `serve_policy.sh`, `eval_libero.sh`, `aloha_sim_eval.py`, `inference_walkthrough.py`, `finetune_lora_demo.sh`, `check_openpi_lab.sh`
  - `docs/01..06`

## Start ("start my openpi lab")
Load `runpod:runpod-mcp` first. Quote the price, then create:
1. **GPU:** no RTX/ray-tracing requirement (MuJoCo renders with EGL), but **prefer Ampere/Ada**: LIBERO's client pins old torch (cu113).
   - Order: RTX A6000 (community ~$0.33/hr), A40 (secure ~$0.59/hr; verified), L40S, RTX 6000 Ada, RTX 4090 (24 GB: inference only, LoRA is tight).
   - Full fine-tuning needs A100/H100 80 GB; **ask first**.
2. **`create-pod`** with:
   - `name: pi-gpu`, `image: nvidia/cuda:12.4.1-base-ubuntu22.04`, `ports: ["22/tcp"]`, `disk: 150`
   - `gpu: {id, count: 1, minCudaVersion: "12.4"}`
   - `entrypoint: ["/bin/bash","-c"]`, `cmd: [<contents of pod/boot_cmd.sh>]` (sshd + rsync, key-only)
   - `env: {PUBLIC_KEY: <~/.ssh/id_ed25519.pub>, NVIDIA_DRIVER_CAPABILITIES: "all"}`
3. Poll `get-pod` until `ssh.direct` is set. Then run `bin/pilab.sh connect <ip> <port>` and `bin/pilab.sh provision` (background).
4. Hand over:
   - **VS Code:** Remote-SSH → `pi-gpu` → `/root/openpi_lab`, then `docs/01_start_here.md`.
   - The pod id and price, and "say *save and destroy my openpi lab* when done".

## Save / destroy
- **Save:** `pilab.sh save` (rsync `--update`; excludes `.venv`, checkpoints and caches, plus a git commit).
- **Destroy:** save first, then `delete-pod` **only for the pod this conversation created or the user named**. Confirm with `list-pods`, then remove the SSH entry: `lab-ssh-config.py --remove pi-gpu`.
- **Other pods:** never touch `lab-cpu`/`lab-gpu` (robotics-lab) or other pods.

## Gotchas (all hit for real)
- **Base image:** `ss` isn't in `nvidia/cuda` base images. Check the port with `(echo > /dev/tcp/127.0.0.1/8000)`. That probe makes the server log a harmless `InvalidMessage`.
- **First inference:** the first inference after the server starts compiles CUDA kernels (`ptxas` at 100% CPU) for 1–3 minutes. This isn't a hang.
- **GPU memory:** JAX pre-allocates 75% of GPU memory, so stop the policy server before running the walkthrough or training (`serve_policy.sh stop`). Training uses `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`.
- **LIBERO:**
  - it prompts for a dataset path on first import, so `30_sim_envs.sh` pre-writes `~/.libero/config.yaml`
  - the "datasets path does not exist" warnings are harmless for evaluation
- **Server defaults** (`scripts/serve_policy.py`): `--env LIBERO` → `pi05_libero` (π0.5); `--env ALOHA_SIM` → `pi0_aloha_sim` (π0); `--env DROID` → `pi05_droid`.
- **LoRA demo config:** `pi0_libero_low_mem_finetune` (pi0_base + gemma_2b_lora + gemma_300m_lora). Dataset: `physical-intelligence/libero` (HF, LeRobot).
- **Separate environments:** keep the three Python environments apart (3.11 server, 3.8 LIBERO, 3.10 ALOHA); they only talk over the websocket.
- **Fine-tuning needs a Hugging Face token:** the `physical-intelligence/libero` training set (~35 GB, 1,699 files) gets HTTP 429 rate-limited without one. The user must create a free read token and run `uv run huggingface-cli login` on the pod themselves; never handle or commit the token.

## Verified results (2026-12-06, A40)
- `check_openpi_lab.sh`: 10/10 PASS.
- LIBERO `libero_spatial` with π0.5: **95%** (19/20, 2 trials per task). The one failure was the "bowl in the top drawer" task.
- ALOHA TransferCube with π0: 20% (1/5), 40% (4/10) at the 300-step limit; 50% (5/10) at 400 steps. The policy is stochastic, so use many episodes.
- Walkthrough: π0.5 has 3.35 B parameters and returns 10×7 actions at ~141 ms per call; π0 has 3.24 B parameters and returns 50×14 actions at ~138 ms. The first call takes ~50 s (JIT compilation).
- LoRA demo: **not yet run**. The dataset download hit the HF 429 limit.
