"""Open the box: what goes into a pi model and what comes out.

Run (stop the policy server first, both want the GPU):
    serve_policy.sh stop
    cd ~/openpi && uv run python ~/openpi_lab/scripts/inference_walkthrough.py --config pi05_libero

Prints, step by step:
  1. the model configuration (architecture sizes, action horizon, token budget)
  2. the raw observation a robot sends (keys, shapes, dtypes)
  3. what the input transforms turn it into (the model's view)
  4. the output action chunk (shape, meaning per column), and timing: first call (JIT compile) vs. steady state
  5. parameter count per top-level module (vision encoder, language model, action expert)
Results are also written to ~/openpi_lab/results/walkthrough_<config>.md
"""
import argparse
import pathlib
import time

import jax
import numpy as np

from openpi.policies import aloha_policy, libero_policy, policy_config
from openpi.shared import download
from openpi.training import config as _config

p = argparse.ArgumentParser()
p.add_argument("--config", default="pi05_libero", choices=["pi05_libero", "pi0_aloha_sim"])
a = p.parse_args()
CKPT = {"pi05_libero": "gs://openpi-assets/checkpoints/pi05_libero",
        "pi0_aloha_sim": "gs://openpi-assets/checkpoints/pi0_aloha_sim"}[a.config]
out_lines = []


def say(*x):
    s = " ".join(str(i) for i in x)
    print(s, flush=True)
    out_lines.append(s)


def shape_of(v):
    if isinstance(v, np.ndarray) or hasattr(v, "shape"):
        return f"{tuple(v.shape)} {getattr(v, 'dtype', '')}"
    if isinstance(v, dict):
        return {k: shape_of(vv) for k, vv in v.items()}
    return repr(v)[:80]


say(f"# Inference walkthrough: `{a.config}`\n")
say("## 1. Model configuration")
cfg = _config.get_config(a.config)
m = cfg.model
for k in ("pi05", "paligemma_variant", "action_expert_variant", "action_dim", "action_horizon", "max_token_len"):
    if hasattr(m, k):
        say(f"- **{k}**: `{getattr(m, k)}`")
say(f"- JAX devices: `{jax.devices()}`")
say("\n_action_horizon_ = how many future actions the model predicts per call (an **action chunk**).")
say("_action_dim_ = internal padded action size (32); each robot only uses its first N columns.\n")

say("## 2. Load the trained policy (checkpoint + normalisation stats + transforms)")
t = time.time()
ckpt = download.maybe_download(CKPT)
policy = policy_config.create_trained_policy(cfg, ckpt)
say(f"- loaded from `{ckpt}` in {time.time()-t:.1f}s\n")

say("## 3. The raw observation a robot/simulator sends")
example = libero_policy.make_libero_example() if "libero" in a.config else aloha_policy.make_aloha_example()
if "libero" in a.config:
    example["prompt"] = "pick up the black bowl between the plate and the ramekin and place it on the plate"
for k, v in example.items():
    say(f"- `{k}`: {shape_of(v)}")
say("\n(Images are camera frames, `state` is the robot's joint/gripper/end-effector state, `prompt` is the task in plain English.)\n")

say("## 4. Run the model")
t = time.time(); r = policy.infer(example); t_first = time.time() - t
times = []
for _ in range(5):
    t = time.time(); r = policy.infer(example); times.append(time.time() - t)
acts = np.asarray(r["actions"])
say(f"- output keys: {list(r.keys())}")
say(f"- `actions` shape: **{acts.shape}** = (action_horizon steps, robot action size)")
say(f"- first call: {t_first:.2f}s (includes JIT compilation); steady state: {np.mean(times)*1000:.0f} ms per call (mean of 5)")
if "libero" in a.config:
    say("- LIBERO action columns: `[dx, dy, dz, droll, dpitch, dyaw, gripper]` (end-effector delta + gripper open/close)")
else:
    say("- ALOHA action columns: 14 = 2 arms x (6 joint positions + 1 gripper)")
np.set_printoptions(precision=3, suppress=True)
say("- first 3 actions of the chunk:\n```\n" + str(acts[:3]) + "\n```")
if "policy_timing" in r:
    say(f"- server-side timing: {r['policy_timing']}")

say("\n## 5. Parameter count (where the model's size is)")
try:
    import flax.nnx as nnx
    model = policy._model  # noqa: SLF001
    state = nnx.state(model, nnx.Param)
    flat = jax.tree_util.tree_flatten_with_path(state)[0]
    groups = {}
    for path, leaf in flat:
        top = "/".join(str(getattr(p_, "key", p_)) for p_ in path[:2])
        groups[top] = groups.get(top, 0) + int(np.prod(leaf.shape))
    total = sum(groups.values())
    for g, n in sorted(groups.items(), key=lambda x: -x[1])[:8]:
        say(f"- `{g}`: {n/1e6:,.0f} M")
    say(f"- **total: {total/1e9:.2f} B parameters**")
except Exception as e:  # the internals differ between versions; the rest of the walkthrough still holds
    say(f"- (parameter breakdown unavailable in this version: {e})")

dest = pathlib.Path.home() / f"openpi_lab/results/walkthrough_{a.config}.md"
dest.write_text("\n".join(out_lines) + "\n")
print(f"\nwritten: {dest}")
