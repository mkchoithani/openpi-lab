# Learning path: mastering π models (about 3 weeks, ~1.5 h/day)

Each exercise ends with something you write into `notes/` (synced to your Mac), so the team learns from it too.
GPU time ≈ $0.35–0.60/h; destroy the pod after each session.

## Week 1: use the model and observe it
| Day | Exercise | Write down |
|---|---|---|
| 1 | `check_openpi_lab.sh`; serve π0.5; `eval_libero.sh libero_spatial 2`; watch 3 successes and any failure | what the arm does differently in a failure |
| 2 | Same for `libero_object`, `libero_goal`, `libero_10` (2 trials each) | which suite is hardest and why (long horizon?) |
| 3 | ALOHA: `aloha_sim_eval.py --episodes 10`; then try `AlohaInsertion-v0` | success rates; why the specialist fails on a new task |
| 4 | `inference_walkthrough.py` for both configs | shapes, timing, parameter counts |
| 5 | Change `replan_steps` in `examples/libero/main.py` (1, 5, 10) and rerun one suite | smoothness vs reactivity trade-off |

## Week 2: read the code
| Day | Read | Question to answer |
|---|---|---|
| 6 | `src/openpi/policies/libero_policy.py` | how are images/state/prompt mapped to model inputs? |
| 7 | `src/openpi/models/pi0.py` (`compute_loss`, `sample_actions`) | where is the flow-matching loss? how many denoising steps? |
| 8 | `src/openpi/models/pi0_config.py`, `gemma.py`, `siglip.py` | how big is each part? what does `pi05=True` change? |
| 9 | `src/openpi/transforms.py`, `shared/normalize.py` | what happens to the data before the model sees it |
| 10 | `src/openpi/serving/websocket_policy_server.py`, `packages/openpi-client` | how would you connect a real robot? |

## Week 3: train
| Day | Exercise |
|---|---|
| 11 | `finetune_lora_demo.sh 200`: watch each stage; plot the loss from `results/finetune/train.log` |
| 12 | Evaluate your 200-step model on LIBERO (expect poor results) and explain why |
| 13 | Read `examples/libero/convert_libero_data_to_lerobot.py`; open one LeRobot episode in Python |
| 14 | Design (on paper) the config + transforms for the robotics lab's arm (`lab_arm`): state, actions, cameras |
| 15 | Ask for approval and run a longer LoRA job (e.g. 2–3k steps) if the team wants a real result |

## Going further
- PyTorch version of π0/π0.5 in openpi (`models_pytorch/`): same models, different framework.
- DROID checkpoints (`pi05_droid`) for a real Franka setup.
- Later, connect a π policy server to the ROS 2 lab through a small bridge node (the parallel project).
