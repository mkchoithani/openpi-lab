# Inference walkthrough: `pi0_aloha_sim`

## 1. Model configuration
- **pi05**: `False`
- **paligemma_variant**: `gemma_2b`
- **action_expert_variant**: `gemma_300m`
- **action_dim**: `32`
- **action_horizon**: `50`
- **max_token_len**: `48`
- JAX devices: `[CudaDevice(id=0)]`

_action_horizon_ = how many future actions the model predicts per call (an **action chunk**).
_action_dim_ = internal padded action size (32); each robot only uses its first N columns.

## 2. Load the trained policy (checkpoint + normalisation stats + transforms)
- loaded from `/root/.cache/openpi/openpi-assets/checkpoints/pi0_aloha_sim` in 8.4s

## 3. The raw observation a robot/simulator sends
- `state`: (14,) float64
- `images`: {'cam_high': '(3, 224, 224) uint8', 'cam_low': '(3, 224, 224) uint8', 'cam_left_wrist': '(3, 224, 224) uint8', 'cam_right_wrist': '(3, 224, 224) uint8'}
- `prompt`: 'do something'

(Images are camera frames, `state` is the robot's joint/gripper/end-effector state, `prompt` is the task in plain English.)

## 4. Run the model
- output keys: ['actions', 'policy_timing']
- `actions` shape: **(50, 14)** = (action_horizon steps, robot action size)
- first call: 54.95s (includes JIT compilation); steady state: 138 ms per call (mean of 5)
- ALOHA action columns: 14 = 2 arms x (6 joint positions + 1 gripper)
- first 3 actions of the chunk:
```
[[-0.001 -0.698  1.085 -0.032 -0.435 -0.045  0.311 -0.036 -0.3    0.911
  -0.121 -0.233 -0.025  0.973]
 [-0.001 -0.703  1.088 -0.032 -0.433 -0.045  0.31  -0.035 -0.304  0.915
  -0.119 -0.231 -0.029  0.953]
 [-0.001 -0.701  1.09  -0.032 -0.432 -0.045  0.312 -0.036 -0.304  0.915
  -0.121 -0.232 -0.023  0.932]]
```
- server-side timing: {'infer_ms': 106.59841191954911}

## 5. Parameter count (where the model's size is)
- `PaliGemma/llm`: 2,820 M
- `PaliGemma/img`: 415 M
- `action_time_mlp_in/kernel`: 2 M
- `action_time_mlp_out/kernel`: 1 M
- `action_in_proj/kernel`: 0 M
- `action_out_proj/kernel`: 0 M
- `state_proj/kernel`: 0 M
- `action_in_proj/bias`: 0 M
- **total: 3.24 B parameters**
