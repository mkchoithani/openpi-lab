# openpi_lab: learn Physical Intelligence's π models in simulation

A reproducible, disposable cloud lab for **π0 / π0.5** (openpi) with the **LIBERO** and **ALOHA sim**
benchmarks. Parallel to (and independent from) the ROS 2 `robotics_lab`.

| | |
|---|---|
| Start | `docs/01_start_here.md` (first hour), then `docs/05_learning_path.md` (3-week path) |
| Theory | `docs/02_how_pi_models_work.md` |
| Run sims | `docs/03_running_simulations.md` |
| Train | `docs/04_finetuning.md` |
| Problems | `docs/06_troubleshooting.md` |
| Results | `results/` (summaries, sample videos, walkthrough output, check reports) |
| Team setup | `ONBOARDING.md` |

Versions (verified 2026-12-06): openpi `215abfb` (2026-08-24), JAX 0.5.3, Ubuntu 22.04,
NVIDIA A40 48 GB (driver 595.112.07). Models: `pi05_libero` (π0.5), `pi0_aloha_sim` (π0), LoRA demo `pi0_libero_low_mem_finetune`.

Credits: openpi, models and checkpoints by Physical Intelligence (Apache-2.0, https://github.com/Physical-Intelligence/openpi);
LIBERO (Lifelong-Robot-Learning); gym-aloha / ALOHA (ACT authors). This repo only adds scripts, docs and results.
