# How π (pi) models work

Physical Intelligence's models are **vision-language-action (VLA)** models. You give them camera images, the robot's
current state and a sentence ("put the bowl on the plate"); they return the robot's **next motions**.
Facts below come from the openpi code we run (commit `215abfb`) and Physical Intelligence's papers/blog;
where something is the paper's claim rather than something we measured, it says so.

## 1. The family
| Model | Idea | In openpi |
|---|---|---|
| **π0** (2024) | a vision-language model (PaliGemma: SigLIP image encoder + Gemma 2B language model) plus a smaller **action expert** (Gemma ~300M) that generates actions with **flow matching** | `pi0_*` configs, JAX + PyTorch |
| **π0-FAST** | same backbone, but actions are turned into **tokens** (FAST = frequency-space compression of action sequences) and generated one token at a time like text | `pi0_fast_*` configs, JAX only |
| **π0.5** (2025) | π0 architecture trained on much broader, mixed data (several robots, web data, high-level subtask prediction) for better **open-world generalisation**; the version here uses the flow-matching action expert | `pi05_*` configs, JAX + PyTorch |

## 2. One inference call, step by step
(Run `scripts/inference_walkthrough.py` to see real shapes and timings on your GPU.)
```
robot/simulator                          policy server (GPU)
─────────────────                        ──────────────────────────────────────────────────────────
camera images (e.g. 2 x 224x224 RGB) ─┐
robot state (joints / end-effector)  ─┼─▶ input transforms: rename keys, resize/pad images, normalise state
instruction "put the bowl on the plate"┘   (using the checkpoint's norm stats), tokenize the prompt
                                         ▼
                                         vision encoder (SigLIP) turns each image into tokens
                                         language model (Gemma 2B) reads image tokens + prompt tokens
                                         ▼
                                         action expert: starts from random noise for a whole action chunk
                                         and refines it in ~10 small "flow" steps, conditioned on the
                                         language model's internal state  ← flow matching
                                         ▼
                                         output transforms: un-normalise, keep the robot's real action columns
◀── action chunk: H future actions (pi05_libero: 10 x 7 = [Δxyz, Δrpy, gripper]; pi0_aloha_sim: 50 x 14 joints)
```
**Action chunking:** the model predicts H actions at once; the client executes only the first few
(`replan_steps` = 5 in LIBERO, `action_horizon` = 10 in the ALOHA client) and then asks again with fresh images.
That makes motion smooth (no decision every 20 ms) but still reactive.

**Why a server?** Robots and simulators run their own software stacks (LIBERO needs Python 3.8!). The model
runs once, on the GPU, behind a websocket on port 8000; any client that sends the right dictionary can use it.
This is exactly how you would later connect a real robot or your ROS 2 lab.

### Measured in this lab (A40 48 GB, `scripts/inference_walkthrough.py`, 2026-12-06)
| | π0.5 `pi05_libero` | π0 `pi0_aloha_sim` |
|---|---|---|
| parameters | **3.35 B** (Gemma LM + action expert 2,936 M, SigLIP vision 415 M) | **3.24 B** (2,820 M + 415 M) |
| prompt token budget (`max_token_len`) | 200 | 48 |
| action chunk per call | **10 x 7** | **50 x 14** |
| inputs | agent image + wrist image (224x224), state (8), prompt | 4 camera slots (sim fills `cam_high`), state (14), prompt |
| latency | first call 47 s (JIT compile), then **~141 ms/call** (server-side ~101 ms) | first 55 s, then ~138 ms |
| state input | no `state_proj` layer (π0.5 handles state differently; the LIBERO config sets `discrete_state_input=False`; read `pi0.py` to see how) | `state_proj`: state enters as a continuous token |
| timestep conditioning | `time_mlp_*` (π0.5 style) | `action_time_mlp_*` (π0 style) |

## 3. Normalisation stats (easy to overlook, critical)
Every dataset has different units and ranges. Before training, openpi computes the mean/std (and quantiles) of
each state and action dimension (`compute_norm_stats.py`). The model only sees normalised numbers. A checkpoint
ships with its stats in `assets/`; using the wrong stats makes a good model look broken.

## 4. Training = pre-training + fine-tuning
- **Pre-training** (done by Physical Intelligence): huge mixed robot dataset → `pi0_base`, `pi05_base`.
- **Fine-tuning** (what you do): your robot's demonstrations in **LeRobot** format → a specialist, e.g.
  `pi05_libero` (LIBERO sim) or `pi0_aloha_sim` (ALOHA transfer-cube).
  - **Full fine-tuning** updates all ~3B parameters: > 70 GB GPU memory (A100/H100 80 GB).
  - **LoRA** freezes the big model and trains small adapter matrices: > 22.5 GB (our A40 48 GB is fine).
- The training loss is the flow-matching loss: how well the action expert predicts the "velocity" that turns noise
  into the demonstrated actions.

## 5. The two benchmarks in this lab
| | LIBERO | ALOHA sim |
|---|---|---|
| Robot | 1 Franka-style arm, 7-D actions (end-effector delta + gripper) | 2 ViperX arms, 14-D actions (6 joints + gripper each) |
| Tasks | 4 suites x 10 tasks: spatial, object, goal, long-horizon (libero_10) | TransferCube (also Insertion) |
| Model served | π0.5 `pi05_libero` | π0 `pi0_aloha_sim` |
| Client env | Python 3.8, robosuite + MuJoCo | Python 3.10, gym-aloha + MuJoCo |
| Success | task predicate true within the step budget | max reward 4/4 (cube transferred) |
| Published number | π0.5: 98.8 / 98.2 / 98.0 / 92.4 % (openpi README) | (none listed in openpi) |
| **Measured here** | libero_spatial **95%** (19/20, 2 trials/task) | TransferCube **40%** (4/10, 300-step limit), **50%** (5/10, 400 steps); a 5-episode run gave 20% |

## 6. Things to keep in mind
- These are **specialists after fine-tuning**: `pi05_libero` knows LIBERO's arm and cameras, not your humanoid.
  A new robot needs its own demonstrations + fine-tuning.
- Results vary run to run (random initial object positions, model sampling). Small evaluations (a few trials per
  task) have wide error bars; the published numbers use 50 trials per task.
- openpi is tested on Ubuntu 22.04 + NVIDIA GPUs only (hence the cloud pod).
