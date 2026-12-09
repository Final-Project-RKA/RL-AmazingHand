"""Hand-tuned gait baseline: open-loop oscillators (a CPG) driving the fingers.

What the fingers can do, measured at "home" with the hand pinned in the air:
- Index, middle and ring point toward +x; the thumb points toward -x.
- "Curl" (the finger's two motors turn opposite ways) moves the fingertip 30-50 mm along
  x over +-0.5 rad. Curl +a moves index/middle/ring tips toward -x and the thumb tip
  toward +x.
- "Side" (both motors turn the same way) moves the fingertip 10-19 mm along y.
- Neither mode lifts a fingertip much: it sits at the bottom of its arc, rising about 8 mm
  at +-0.5 rad (the thumb up to 28 mm).

So the gait cannot simply lift each foot. Each finger follows a stroke along x: a
"stance" part where the tip moves back (pushing the hand forward) and a quicker return
("duty" sets the split). The fingers are offset in phase by a gait pattern, and an
optional side motion makes the tip path an ellipse. A grid search picks the parameters.

    python cpg.py           # search, then score the best gaits on full episodes
"""

import itertools
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np

from evaluate import make_rollout, report, run
from hand_env import ACTION_SCALE, CONTROL_DT, EPISODE_STEPS, HandEnv

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"

# Curl sign that moves each fingertip toward +x (index, middle, ring, thumb).
TIP_FORWARD = jnp.array([-1.0, -1.0, -1.0, 1.0])

# Phase of each finger in the cycle (index, middle, ring, thumb).
PATTERNS = {
    "wave": [0.0, 0.25, 0.5, 0.75],
    "wave_back": [0.75, 0.5, 0.25, 0.0],
    "pairs": [0.0, 0.5, 0.0, 0.5],  # index+ring, then middle+thumb
    "thumb_vs_fingers": [0.0, 0.0, 0.0, 0.5],
    "together": [0.0, 0.0, 0.0, 0.0],
}

# Search grid. Angles are in rad of servo travel; the total is clipped to ACTION_SCALE.
# Narrowed from a first, coarser search (2026-12-08): strokes above 0.2 and 3 Hz fell, and a
# +0.2 bias never ranked. Frequencies refined to 0.25 Hz steps (2026-12-09) after a fixed
# 2.25 Hz gait walked 0.830 m against 0.585 m for the 2.0 Hz best of the 0.75-2.0 Hz grid.
GRID = {
    "pattern": list(PATTERNS),
    "freq": [1.5, 1.75, 2.0, 2.25, 2.5, 2.75],  # Hz; below 1.5 never made the top 10
    "stroke": [0.1, 0.15, 0.2, 0.25],  # curl amplitude
    "duty": [0.25, 0.5, 0.75],  # fraction of the cycle spent in stance
    "side": [(0.0, 0.0), (0.2, 0.0), (0.2, 0.25), (0.2, -0.25)],  # amplitude, phase lag (cycles)
    "bias": [-0.2, -0.1, 0.0],  # curl offset, toward +x for every finger
}
STAND = {"pattern": "together", "freq": 1.0, "stroke": 0.0, "duty": 0.5, "side": (0.0, 0.0),
         "bias": 0.0}  # holds the home pose: the do-nothing reference
SEARCH_STEPS = EPISODE_STEPS  # full episodes: 5 s screening missed gaits that fall later
TOP = 10  # gaits re-scored on full episodes
EPISODES = 32  # full episodes per re-scored gait


def stroke_shape(u: jax.Array, duty: jax.Array) -> jax.Array:
    """Tip position along x in [-1, 1] at cycle phase u in [0, 1): moves from front (+1)
    to back (-1) during stance, then returns."""
    stance = 1 - 2 * u / duty
    swing = -1 + 2 * (u - duty) / (1 - duty)
    return jnp.where(u < duty, stance, swing)


def policy(p: dict, obs: jax.Array, step: jax.Array) -> jax.Array:
    """Open-loop: ignores obs. Returns the 8 actions (two motors per finger)."""
    del obs
    return policy_at(p, p["freq"] * step * CONTROL_DT)


def policy_at(p: dict, cycles: jax.Array) -> jax.Array:
    """The gait at a given point of its cycle (cycles elapsed). A caller that changes freq
    mid-episode must advance cycles by freq * CONTROL_DT each step, or the fingers jump."""
    u = jnp.mod(cycles + p["phase"], 1.0)  # per finger
    curl = TIP_FORWARD * (p["stroke"] * stroke_shape(u, p["duty"]) + p["bias"])
    side = p["side"] * jnp.sin(2 * jnp.pi * (u + p["side_lag"]))
    motors = jnp.stack([curl + side, -curl + side], axis=1).reshape(-1)  # m1, m2 per finger
    return jnp.clip(motors / ACTION_SCALE, -1.0, 1.0)


def to_params(combos: list[dict]) -> dict:
    """Stack gait settings into a batched params pytree."""
    return {
        "phase": jnp.array([PATTERNS[c["pattern"]] for c in combos]),
        "freq": jnp.array([c["freq"] for c in combos]),
        "stroke": jnp.array([c["stroke"] for c in combos]),
        "duty": jnp.array([c["duty"] for c in combos]),
        "side": jnp.array([c["side"][0] for c in combos]),
        "side_lag": jnp.array([c["side"][1] for c in combos]),
        "bias": jnp.array([c["bias"] for c in combos]),
    }


def combos() -> list[dict]:
    out = []
    for values in itertools.product(*GRID.values()):
        c = dict(zip(GRID, values))
        if c["side"][0] == 0 and c["side"][1] != 0:
            continue
        out.append(c)
    return out


def rank_score(s: dict) -> np.ndarray:
    """Distance, with falls and palm dragging ruled out: a gait must stay on its fingertips."""
    ok = (s["fell"] == 0) & (s["palm_contact"] < 0.05)
    return np.where(ok, s["distance"], -np.inf)


def main() -> None:
    env = HandEnv()
    key = jax.random.PRNGKey(0)
    grid = combos()

    print(f"search: {len(grid)} gaits, {SEARCH_STEPS * CONTROL_DT:.0f} s each")
    start = time.time()
    scores = run(make_rollout(env, policy, SEARCH_STEPS), to_params(grid), key)
    print(f"  done in {time.time() - start:.0f} s; "
          f"{(scores['fell'] == 0).mean():.0%} stayed up, "
          f"best raw distance {scores['distance'].max():.3f} m")

    order = np.argsort(-rank_score(scores))[:TOP]
    full = make_rollout(env, policy)  # re-score the top gaits on fresh reset noise
    stand = run(full, to_params([STAND] * EPISODES), jax.random.PRNGKey(1))
    print("\nfull 20 s episodes:")
    print(report("stand still", stand))

    results = []
    for rank, i in enumerate(order):
        params = jax.tree.map(lambda x: jnp.repeat(x[i:i + 1], EPISODES, 0), to_params(grid))
        s = run(full, params, jax.random.PRNGKey(2 + rank))
        print(report(f"#{rank + 1} {grid[i]}", s))
        results.append({"gait": grid[i], **{k: float(v.mean()) for k, v in s.items()}})

    best = max(results, key=lambda r: r["distance"] if r["fell"] == 0 else -np.inf)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "cpg.json"
    out.write_text(json.dumps({"best": best, "stand_still": {k: float(v.mean())
                               for k, v in stand.items()}, "top": results}, indent=2))
    print(f"\nbest: {best['gait']}, {best['distance']:.3f} m in 20 s; saved {out}")


if __name__ == "__main__":
    main()
