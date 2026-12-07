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
