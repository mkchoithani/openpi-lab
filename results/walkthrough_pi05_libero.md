# Inference walkthrough: `pi05_libero`

## 1. Model configuration
- **pi05**: `True`
- **paligemma_variant**: `gemma_2b`
- **action_expert_variant**: `gemma_300m`
- **action_dim**: `32`
- **action_horizon**: `10`
- **max_token_len**: `200`
- JAX devices: `[CudaDevice(id=0)]`

_action_horizon_ = how many future actions the model predicts per call (an **action chunk**).
_action_dim_ = internal padded action size (32); each robot only uses its first N columns.

## 2. Load the trained policy (checkpoint + normalisation stats + transforms)
- loaded from `/root/.cache/openpi/openpi-assets/checkpoints/pi05_libero` in 10.4s

## 3. The raw observation a robot/simulator sends
- `observation/state`: (8,) float64
- `observation/image`: (224, 224, 3) uint8
- `observation/wrist_image`: (224, 224, 3) uint8
- `prompt`: 'pick up the black bowl between the plate and the ramekin and place it on the pl

(Images are camera frames, `state` is the robot's joint/gripper/end-effector state, `prompt` is the task in plain English.)

## 4. Run the model
- output keys: ['actions', 'policy_timing']
- `actions` shape: **(10, 7)** = (action_horizon steps, robot action size)
- first call: 47.28s (includes JIT compilation); steady state: 141 ms per call (mean of 5)
- LIBERO action columns: `[dx, dy, dz, droll, dpitch, dyaw, gripper]` (end-effector delta + gripper open/close)
- first 3 actions of the chunk:
```
[[-0.655  0.036 -0.864  0.025 -0.085  0.094  0.992]
 [-0.549 -0.018 -0.751  0.027 -0.073  0.066  0.993]
 [-0.445 -0.021 -0.553  0.012 -0.064  0.047 -0.988]]
```
- server-side timing: {'infer_ms': 100.89541296474636}

## 5. Parameter count (where the model's size is)
- `PaliGemma/llm`: 2,936 M
- `PaliGemma/img`: 415 M
- `time_mlp_in/kernel`: 1 M
- `time_mlp_out/kernel`: 1 M
- `action_in_proj/kernel`: 0 M
- `action_out_proj/kernel`: 0 M
- `action_in_proj/bias`: 0 M
- `time_mlp_in/bias`: 0 M
- **total: 3.35 B parameters**
