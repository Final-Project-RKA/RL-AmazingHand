"""Render a 20 s video of a trained PPO policy, and print how its servo commands move.

Same as view_ars.py, for PPO runs (results/<name>.json and <name>_params.pkl). --best uses
<name>_best_params.pkl, the checkpoint with the best eval distance.

    python view_ppo.py ppo_v2 --best        # writes results/ppo_v2_best.mp4
"""

import argparse
import json

import jax
import numpy as np
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from cpg import RESULTS
from evaluate_sim2real import ideal_kwargs
from hand_env import EPISODE_STEPS, HandEnv
from view_ars import action_report, render


def rollout(name: str, params_file: str):
    settings = json.loads((RESULTS / f"{name}.json").read_text())["settings"]
    env = HandEnv(**ideal_kwargs(settings))  # reward settings don't affect the rollout
    nets = ppo_networks.make_ppo_networks(
        env.obs_size, env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(settings.get("policy_layers", [128] * 4)))
    act = ppo_networks.make_inference_fn(nets)(model.load_params(str(RESULTS / params_file)),
                                               deterministic=True)

    def body(st, _):
        a = act(st.obs, jax.random.PRNGKey(0))[0]
        st = env.step(st, a)
        return st, (st.data.qpos, a)

    _, (qpos, acts) = jax.jit(lambda k: jax.lax.scan(body, env.reset(k), None,
                                                     length=EPISODE_STEPS))(jax.random.PRNGKey(0))
    return np.asarray(qpos), np.asarray(acts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--best", action="store_true", help="use the best checkpoint")
    args = ap.parse_args()
    tag = f"{args.name}_best" if args.best else args.name
    qpos, acts = rollout(args.name, f"{tag}_params.pkl")
    action_report(acts)
    print(f"palm moved {qpos[-1, 0] - qpos[0, 0]:+.3f} m along x")
    out = str(RESULTS / f"{tag}.mp4")
    render(qpos, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
