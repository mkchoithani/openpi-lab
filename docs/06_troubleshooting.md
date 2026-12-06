# Troubleshooting (all seen while building this lab)

| Symptom | Cause | Fix |
|---|---|---|
| `ss: command not found` in a wait loop | `nvidia/cuda` base images are minimal | scripts use bash's `/dev/tcp`; `iproute2` is now installed by `10_base.sh` |
| server log: `InvalidMessage: did not receive a valid HTTP request` | a port check (or browser) connected without speaking websocket | harmless |
| LIBERO episode 1 "hangs" for 1–3 min; `ptxas` at 100% CPU | JAX compiles GPU kernels on the first inference after the server starts | wait; later calls are fast |
| `[Warning]: datasets path ... does not exist!` | LIBERO's config points to demo datasets we don't need for evaluation | harmless |
| LIBERO asks "Do you want to specify a custom path for the dataset folder?" | first import without `~/.libero/config.yaml` | `30_sim_envs.sh` pre-writes it |
| EGL / `Cannot initialize a EGL device display` | NVIDIA EGL not visible in the container | pod env `NVIDIA_DRIVER_CAPABILITIES=all`; `10_base.sh` writes `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`; fallback `MUJOCO_GL=osmesa` (slow, CPU) |
| `RESOURCE_EXHAUSTED` / out of memory when training or running the walkthrough | the policy server already holds 75% of GPU memory (JAX pre-allocation) | `serve_policy.sh stop` first; for training `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9` |
| `Norm stats not found in ~/openpi/assets/...` while serving | normal for downloaded checkpoints; stats load from the checkpoint's own `assets/` | harmless (the next log line says they were loaded) |
| `create-pod` 400 "no instances" | GPU taken between the stock read and the create | try the next GPU in the skill's order or the other cloud |
| very low success on a new task (e.g. ALOHA Insertion) | fine-tuned checkpoints are specialists | expected; fine-tune on demos of that task |
| `429 Client Error: Too Many Requests` from huggingface.co during fine-tuning | the LIBERO training set is ~35 GB in 1,699 files; anonymous downloads are rate-limited per IP (we got 25 GB before the block) | free Hugging Face account → read token → on the pod `cd ~/openpi && uv run huggingface-cli login`; never commit the token |
