# fp

## Setup

The hand model and scene come from `RL-Assets-2026`, which this repo ignores. Place
it at `fp/RL-Assets-2026/` and keep it pulled; our scripts load its `world.xml`
directly (paths in `src/scene.py`). The mesh files go in `RL-Assets-2026/assets/`.
That folder is ignored by the assets repo, so a clone of it may not include them.

## Scripts

- `uv run python src/fall.py`: drop the hand onto the floor in the MuJoCo viewer.
- `uv run python src/check_model.py`: headless 2-second simulation of the scene.
- `uv run python src/test_loader.py`: check the model loads and the `home` keyframe stands.
- `uv run python src/hold_test.py`: check the motors hold the hand up in the `home` pose.
- `uv run python src/ars.py --quick` / `src/ppo.py --quick`: smoke-test the trainers. Both take the
  `HandEnv` flags from `src/brax_env.py` (`--action-scale`, `--w-clearance`, `--w-drag`, `--clock`,
  `--delay`, `--slew`, `--backlash`, `--mass`, `--kp`, `--jpos-noise`, `--imu-noise`, ...).
- `uv run python src/evaluate_sim2real.py cpg ars_gentle abl_C2`: score runs in the ideal sim and in a
  proxy of the real hand (0.343 kg, 8-15° backlash, 40 ms delay, servo speed limit); writes
  `results/sim2real.json`.

## Notebooks

`notebook/q_learning_xai.ipynb` (Q-learning + XAI) and `notebook/ablation_sim2real.ipynb` (sim-to-real
ablation A1-D1) share one layout: title cell, Import, Konfigurasi, numbered sections with an
**Interpretasi** cell after each result, and a closing Kesimpulan section.
