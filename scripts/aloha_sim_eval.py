"""Run N ALOHA-sim episodes against the openpi policy server and report success.

Same pieces as openpi's examples/aloha_sim/main.py (env + WebsocketClientPolicy + ActionChunkBroker),
written out step by step so you can read how a client talks to a pi model, plus a success summary.
Run inside the ALOHA venv:  examples/aloha_sim/.venv/bin/python aloha_sim_eval.py --episodes 5
Success: TransferCube max reward is 4 (cube lifted by one arm and transferred to the other).
"""
import argparse
import pathlib
import sys
import time

import imageio
import numpy as np

sys.path.insert(0, str(pathlib.Path.home() / "openpi/examples/aloha_sim"))
import env as aloha_env  # noqa: E402  (openpi's wrapper around gym_aloha)
from openpi_client import action_chunk_broker  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=5)
p.add_argument("--task", default="gym_aloha/AlohaTransferCube-v0")
p.add_argument("--max_steps", type=int, default=300,
               help="episode step limit; gym_aloha registers 300 (6 s at 50 Hz); the ACT paper used 400")
p.add_argument("--action_horizon", type=int, default=10)
p.add_argument("--out", default=str(pathlib.Path.home() / "openpi_lab/results/aloha_sim"))
a = p.parse_args()
out = pathlib.Path(a.out); (out / "videos").mkdir(parents=True, exist_ok=True)

# 1. The "brain": a remote policy. infer(obs) -> {"actions": array[action_horizon_of_model, 14]}
remote = websocket_client_policy.WebsocketClientPolicy(host="0.0.0.0", port=8000)
print("server metadata:", remote.get_server_metadata())
# 2. Action chunking: ask the model once, execute the next `action_horizon` actions, then ask again.
policy = action_chunk_broker.ActionChunkBroker(policy=remote, action_horizon=a.action_horizon)

rows = []
for ep in range(a.episodes):
    env = aloha_env.AlohaSimEnvironment(task=a.task, seed=ep)
    if a.max_steps != 300:  # replace gym's registered 300-step TimeLimit
        import gymnasium
        env._gym = gymnasium.wrappers.TimeLimit(env._gym.unwrapped, max_episode_steps=a.max_steps)
    env.reset(); policy.reset()
    frames, t0, calls = [], time.time(), 0
    for step in range(a.max_steps):
        obs = env.get_observation()   # {"state": (14,), "images": {"cam_high": (3,224,224) uint8}}
        if step == 0 and ep == 0:
            print("observation keys/shapes:", {k: (getattr(v, "shape", None) if not isinstance(v, dict) else {kk: vv.shape for kk, vv in v.items()}) for k, v in obs.items()})
        action = policy.infer(obs)     # {"actions": (14,)}: joint targets for 2 arms x (6 joints + gripper)
        env.apply_action(action)
        frames.append(np.transpose(obs["images"]["cam_high"], (1, 2, 0)))
        if env.is_episode_complete():
            break
    reward = env._episode_reward
    ok = reward >= 4
    name = f"episode_{ep:02d}_{'success' if ok else 'failure'}_reward{reward:.0f}.mp4"
    imageio.mimwrite(out / "videos" / name, frames, fps=50)
    rows.append((ep, reward, ok, step + 1, time.time() - t0))
    print(f"episode {ep}: max reward {reward:.0f}/4 -> {'SUCCESS' if ok else 'failure'} ({step+1} steps, {time.time()-t0:.1f}s)", flush=True)

rate = sum(r[2] for r in rows) / len(rows)
md = [f"# ALOHA sim TransferCube: pi0 (pi0_aloha_sim), step limit {a.max_steps}\n", "| episode (seed) | max reward | result | steps | seconds |", "|---|---|---|---|---|"]
md += [f"| {e} | {r:.0f}/4 | {'success' if s else 'failure'} | {n} | {t:.1f} |" for e, r, s, n, t in rows]
md.append(f"\n**Success rate: {rate*100:.0f}% ({sum(r[2] for r in rows)}/{len(rows)})**")
(out / f"summary_{a.max_steps}steps.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
