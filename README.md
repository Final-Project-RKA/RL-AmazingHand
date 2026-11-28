# fp

## Setup

The meshes come from `RL-Assets-2026`, which this repo ignores. Place it at
`fp/RL-Assets-2026/`, with the mesh files in `RL-Assets-2026/assets/`. That folder
is also ignored by the assets repo, so a clone of it may not include the meshes.

## Scripts

- `uv run python src/fall.py`: drop the hand onto the table in the MuJoCo viewer.
- `uv run python src/check_model.py`: headless 2-second simulation of the scene.
- `uv run python src/test_loader.py`: check the hand model loads, faces down and steps.

## Known issue

The palm's mass and inertia are near-zero placeholders. Fix them before RL training.
