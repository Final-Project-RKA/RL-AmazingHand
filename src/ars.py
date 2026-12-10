"""ARS (Augmented Random Search, Mania et al. 2018) with Brax: a linear policy from the
observation straight to the 8 servo targets, every 0.02 s. No gait, no CPG.

Each epoch tries `directions` random perturbations of the weight matrix W, plus and minus,
one 20 s episode each, then moves W toward the directions that scored better. Observations
are normalized with running statistics (ARS V2).

Scored at the end on the same 32 episodes and metrics as cpg.py and q_learning.py.

    python ars.py --quick                    # smoke test, nothing saved
    python ars.py --clock 2.25 --steps 20e6  # with a 2.25 Hz clock input
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ars import train as ars

from brax_env import BraxHandEnv
from cpg import RESULTS
from evaluate import make_rollout, report, run
from hand_env import EPISODE_STEPS, HandEnv

EVAL_EPISODES = 32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test, nothing saved")
    ap.add_argument("--steps", type=float, default=20e6, help="training control steps")
    ap.add_argument("--clock", type=float, default=None, help="clock input frequency, Hz")
    ap.add_argument("--directions", type=int, default=128,
                    help="2 envs each; MJX needs about 256 envs to fill the GPU")
    ap.add_argument("--top", type=int, default=64, help="best directions used per update")
    ap.add_argument("--episode", type=int, default=500,
                    help="training episode length in steps (scoring always uses 20 s)")
    ap.add_argument("--step-size", type=float, default=0.02)
    ap.add_argument("--noise", type=float, default=0.03, help="perturbation std")
    ap.add_argument("--reward-shift", type=float, default=0.0,
                    help="subtracted from each step's reward (ARS uses it to cancel the "
                         "alive bonus so standing still isn't a comfortable optimum)")
    ap.add_argument("--evals", type=int, default=20)
    ap.add_argument("--progress-cap", type=float, default=2.0,
                    help="reward counts forward speed up to this many times the command")
    ap.add_argument("--w-action-rate", type=float, default=0.05, help="jerky-command penalty")
    ap.add_argument("--w-torque", type=float, default=0.05, help="servo load penalty")
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--name", default="ars", help="results file name")
    args = ap.parse_args()
    if args.quick:
        args.steps, args.directions, args.top, args.evals = 2 * 16 * 100 * 2, 16, 8, 2
        args.episode = 100

    env_kwargs = dict(clock_hz=args.clock, progress_cap=args.progress_cap,
                      w_action_rate=args.w_action_rate, w_torque=args.w_torque)
    env = BraxHandEnv(**env_kwargs)
    curve = []
    start = time.time()

    def progress(step, m):
        row = {"step": step, "seconds": round(time.time() - start, 1),
               "reward": float(m["eval/episode_reward"]),
               "distance": float(m["eval/episode_distance"]),
               "fell": float(m["eval/episode_fell"]),
               "length": float(m["eval/avg_episode_length"])}
        curve.append(row)
        print(f"  {step / 1e6:6.2f}M steps, {row['seconds']:6.0f} s: reward {row['reward']:8.1f}, "
              f"distance {row['distance']:.3f} m, fell {row['fell']:.0%}, "
              f"length {row['length']:.0f}", flush=True)

    print(f"ARS: {args.steps / 1e6:.1f}M steps, {args.directions} directions (top {args.top}), "
          f"{args.episode * 0.02:.0f} s episodes, "
          f"step {args.step_size}, noise {args.noise}, reward shift {args.reward_shift}, "
          f"progress cap {args.progress_cap}, action-rate {args.w_action_rate}, "
          f"torque {args.w_torque}, "
          f"clock {args.clock} Hz, obs {env.observation_size}, seed {args.seed}")
    make_policy, params, _ = ars.train(
        environment=env, num_timesteps=int(args.steps), episode_length=args.episode,
        number_of_directions=args.directions, top_directions=args.top,
        step_size=args.step_size, exploration_noise_std=args.noise,
        normalize_observations=True, reward_shift=args.reward_shift,
        num_evals=args.evals, num_eval_envs=EVAL_EPISODES, progress_fn=progress, seed=args.seed)
    train_s = time.time() - start
    print(f"  trained in {train_s:.0f} s")

    # Score on the plain env with the same metrics and episodes as the other methods.
    normalizer, weights = params

    def policy(p, obs, step):
        del step
        norm, w = p
        return jnp.clip(running_statistics.normalize(obs, norm) @ w, -1.0, 1.0)

    batched = jax.tree.map(lambda x: jnp.repeat(jnp.asarray(x)[None], EVAL_EPISODES, 0), params)
    scores = run(make_rollout(HandEnv(**env_kwargs), policy), batched,
                 jax.random.PRNGKey(42))
    print(report(args.name, scores))

    if args.quick:
        return
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / f"{args.name}_params.npz", weights=np.asarray(weights),
             mean=np.asarray(normalizer.mean), std=np.asarray(normalizer.std))
    out = RESULTS / f"{args.name}.json"
    out.write_text(json.dumps({
        "settings": vars(args),
        "train_seconds": round(train_s, 1),
        "scores": {"mean": {k: float(v.mean()) for k, v in scores.items()},
                   "std": {k: float(v.std()) for k, v in scores.items()}},
        "curve": curve,
    }, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
