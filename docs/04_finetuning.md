# Fine-tuning a π model (LoRA)

Fine-tuning = teaching a pre-trained π model **your robot and your tasks** from demonstrations.
`scripts/finetune_lora_demo.sh` runs the whole pipeline at toy scale so you can see each stage.

## The pipeline
| Stage | Command (inside `~/openpi`) | What happens | Notes |
|---|---|---|---|
| 1. Data | (automatic) | `physical-intelligence/libero` downloads from Hugging Face in **LeRobot** format: per-frame images, state, actions, task text | your own robot: record demos → convert to LeRobot (see `examples/libero/convert_libero_data_to_lerobot.py`) |
| 2. Norm stats | `uv run scripts/compute_norm_stats.py --config-name pi0_libero_low_mem_finetune [--max-frames N]` | mean/std/quantiles of every state and action dimension → `assets/` | must be recomputed for every new dataset |
| 3. Train | `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi0_libero_low_mem_finetune --exp-name=NAME --overwrite` | loads `pi0_base` weights, adds LoRA adapters to the Gemma 2B backbone and 300M action expert, freezes the rest, optimises the flow-matching loss | defaults: 30,000 steps, batch 32 |
| 4. Checkpoint | `checkpoints/<config>/<exp>/<step>/` | params + train state + norm stats | only the newest/periodic ones are kept |
| 5. Evaluate | `serve_policy.sh <config> <ckpt dir>` then `eval_libero.sh` | your model, same client | compare with `pi05_libero` |

## Key config choices (`src/openpi/training/config.py`)
- `model=Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")`: LoRA variants.
- `freeze_filter=...get_freeze_filter()`: which weights stay frozen (everything except LoRA adapters).
- `weight_loader=CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params")`: start from pre-trained weights.
- `extra_delta_transform=True`: convert absolute actions to deltas relative to the current state.
- `ema_decay=None`: no exponential moving average for LoRA.
- Full fine-tuning (`pi05_libero`, `pi0_libero`) trains everything: > 70 GB GPU memory (A100/H100 80 GB).

## Memory and cost
| Run | GPU memory | Our A40 48 GB | Time / cost (estimate) |
|---|---|---|---|
| inference | > 8 GB | yes | n/a |
| LoRA, batch 16–32 | > 22.5 GB | yes | demo 200 steps: minutes, < $0.50 |
| LoRA, 30k steps | > 22.5 GB | yes | many hours: **ask before running** |
| full fine-tune | > 70 GB | no, needs A100/H100 80 GB | many hours at ~$1.4–2.2/h: **ask first** |

## Reading the loss
The loss should fall quickly in the first hundred steps (the adapters learn the new action/state statistics),
then slowly. A falling loss is necessary but **not sufficient**: always judge a policy by rollouts (success rate).

## Your own robot, later
1. Collect demonstrations (teleoperation in sim or real), 50–500+ episodes per task, each with images, state, actions, a task sentence.
2. Convert to LeRobot format; write `*Inputs` / `*Outputs` transforms for your robot (copy `libero_policy.py`).
3. Add a `TrainConfig` (copy `pi0_libero_low_mem_finetune`), compute norm stats, train, evaluate in sim first.
