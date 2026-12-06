# Running the simulators against a π model

Two processes, two terminals (or the scripts below, which do both for you):

```
terminal 1 (openpi env, Python 3.11)                   terminal 2 (simulator env)
cd ~/openpi                                            cd ~/openpi
uv run scripts/serve_policy.py --env LIBERO            source examples/libero/.venv/bin/activate
   → loads pi05_libero, listens on :8000               export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero
                                                       python examples/libero/main.py --args.task-suite-name libero_spatial
```
The client loop (`examples/libero/main.py`), per episode:
1. reset the scene with one of LIBERO's fixed initial states; wait 10 steps for objects to settle
2. every 5 steps (`replan_steps`): send `observation/image` (agent view), `observation/wrist_image`,
   `observation/state` (end-effector pos + axis-angle + gripper = 8 numbers) and `prompt` (the task sentence)
3. receive an action chunk, execute the first 5 actions, repeat
4. success = LIBERO's task predicate; the episode stops at success or at the step budget
   (spatial 220, object 280, goal 300, libero_10 520 steps)
5. save `rollout_<task>_<success|failure>.mp4` (named per task, so with several trials a later trial **overwrites**
   an earlier video with the same outcome: 20 episodes gave 11 files. Edit `video_out_path`/the filename in
   `main.py` if you want every episode)

## Scripts in this lab
| Script | Does |
|---|---|
| `serve_policy.sh libero \| aloha_sim \| <config> <ckpt> \| stop` | start/stop the server in the background, wait until :8000 answers |
| `eval_libero.sh [suite] [trials]` | LIBERO evaluation + `results/libero/<suite>/summary.md` table |
| `aloha_sim_eval.py --episodes N` | ALOHA TransferCube evaluation written out step by step + `results/aloha_sim/summary.md` |

## Suites
`libero_spatial` (same objects, different layouts), `libero_object` (different objects), `libero_goal`
(same scene, different goals), `libero_10` (long, multi-step tasks), `libero_90` (90 more tasks).
The published π0.5 numbers use **50 trials per task** (500 episodes per suite, roughly 1–2 h each on our GPU).
A quick check with 2–5 trials per task is enough to learn; it has wide error bars.

## ALOHA
`gym_aloha/AlohaTransferCube-v0`: the right arm picks a cube and hands it to the left arm. Reward 1 = touched,
2 = lifted, 3 = transferred touching, **4 = transferred and lifted by the other arm (success)**.
Also try `--task gym_aloha/AlohaInsertion-v0` (the pi0_aloha_sim checkpoint was fine-tuned for TransferCube, so
expect it to struggle: a good lesson in how specialised fine-tuned policies are).

## Watching it live instead of videos
Videos are the simplest. For a live window you need a desktop on the pod (not installed by default; see the
robotics lab's TigerVNC + Screen Sharing approach) and `--display` / `MUJOCO_GL=glx`.
