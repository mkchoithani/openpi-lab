# ALOHA sim findings (pi0_aloha_sim, TransferCube), 2026-12-06

| Run | Step limit | Episodes | Success |
|---|---|---|---|
| 1 | 300 (gym_aloha's registered `max_episode_steps`) | 5 | 20% (1/5) |
| 2 | 300 | 10 | 40% (4/10) |
| 3 | 400 (episode length used in the ACT/ALOHA paper) | 10 | 50% (5/10) |

What this teaches:
- **Stochastic policy**: the same seeds gave different outcomes across runs. Flow matching starts every action chunk
  from random noise, so evaluate with many episodes before trusting a number.
- **Time limit matters a little**: successes take ~230–355 steps; the 300-step limit cuts off some slow successes.
- **Most failures are early**: rewards 0–2 mean the cube was not grasped/lifted. The bottleneck is grasping, not time.
- openpi publishes no ALOHA-sim success rate, so these are our baseline numbers.
