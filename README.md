# fp

## Setup

The meshes come from `RL-Assets-2026`, which this repo ignores. Place it at
`fp/RL-Assets-2026/`, with the mesh files in `RL-Assets-2026/assets/`. That folder
is also ignored by the assets repo, so a clone of it may not include the meshes.

## Scripts

- `uv run python src/fall.py`: drop the hand onto the table in the MuJoCo viewer.
- `uv run python src/check_model.py`: headless 2-second simulation of the scene.
- `uv run python src/test_loader.py`: check the hand model loads, faces down and steps.
- `uv run python src/hold_test.py`: check the motors can hold the hand up on its fingers.

## Model

`models/amazing_hand_palm_down.xml` is a copy of `RL-Assets-2026/amazing_hand.xml`,
with the differences listed at the top of the file. After pulling new assets, copy
the file again and reapply those differences.
