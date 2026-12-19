"""Grid search of CPG gaits under HandEnv v3's real-hand randomization, to pick the gait that
ppo_prior.py clones into PPO's starting network.

cpg.py's best gait (2.25 Hz, stroke 0.15 rad) walks 0.83 m with ideal servos but its strokes
are smaller than the 8-18 deg slack. Here every gait runs in two conditions: the v3 training
randomization and evaluate_sim2real's proxy_v3, 8 episodes each, and is ranked by its worse
distance of the two (no falls allowed). Writes results/ppo_v3/cpg_search_v3.json.

    python cpg_search_v3.py
"""

import itertools
import json
import time

import jax
import numpy as np

import cpg
import evaluate_sim2real as es
from evaluate import make_rollout, run
from hand_env import HandEnv

# The v3 randomization of the PPO runs (ppo_v2.py flags in notebook/ppo_sim2real.ipynb).
V3_DR = dict(delay=(1, 3), slew=(0.15, 0.23), backlash=(0.14, 0.31), mass=(0.31, 0.42),
             kp=(2.0, 6.0), settle_steps=10, friction=(0.5, 1.2), com_shift=0.004, force=(0.6, 1.0))
GRID = {"pattern": ["pairs", "wave", "thumb_vs_fingers"], "freq": [1.0, 1.5, 2.0, 2.5],
        "stroke": [0.2, 0.3, 0.4], "duty": [0.5, 0.75], "side": [(0.0, 0.0), (0.2, 0.25)],
        "bias": [-0.1, 0.0]}
EPISODES = 8


def main() -> None:
    grid = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    # A CPG ignores observations, so the shaft sensor setting doesn't matter here.
    conds = {"v3_dr": V3_DR, "proxy_v3": {k: v for k, v in es.PROXY_V3.items() if k != "sensor_shaft"}}
    out = {"grid": grid, "episodes": EPISODES, "conditions": {k: str(v) for k, v in conds.items()}}
    for name, cond in conds.items():
        t = time.time()
        sc = run(make_rollout(HandEnv(**cond), cpg.policy),
                 cpg.to_params([g for g in grid for _ in range(EPISODES)]), jax.random.PRNGKey(7))
        out[name] = {k: sc[k].reshape(len(grid), EPISODES).tolist() for k in ("distance", "fell", "load")}
        print(f"{name}: {len(grid)} gaits x {EPISODES} episodes in {time.time() - t:.0f} s")
    d = np.minimum(*(np.mean(out[c]["distance"], 1) for c in conds))
    f = sum(np.mean(out[c]["fell"], 1) for c in conds)
    for i in np.argsort(-(d - f))[:5]:
        print(f"  {grid[i]}: worse distance {d[i]:.3f} m, falls {f[i]:.0%}")
    (cpg.RESULTS / "ppo_v3").mkdir(parents=True, exist_ok=True)
    (cpg.RESULTS / "ppo_v3" / "cpg_search_v3.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
