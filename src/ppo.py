"""PPO with Brax: the deep-RL comparison for ARS. Same env, observations, actions, reward and
scoring; the policy is an MLP (4 x 128, swish) with a separate value network (5 x 256), and
actions come from a tanh-squashed Gaussian.

Hyperparameters start from Brax's quadruped (Barkour) PPO setup with 2,048 envs. MJX
throughput is flat from ~256 envs up (about 3,400 control steps/s while training), so more envs
don't train faster, but they give bigger, less noisy batches. BraxHandEnv reports only falls as done;
Brax's EpisodeWrapper marks timeouts as truncation, which PPO's advantage estimate masks out. Scored at the end with the deterministic
policy (the Gaussian's mean) on the same 32 episodes and metrics as the other methods.

    python ppo.py --quick          # smoke test, nothing saved
    python ppo.py --steps 20e6
"""

import argparse
import functools
import json
import time

import jax
import jax.numpy as jnp
from brax.io import model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from brax_env import BraxHandEnv, add_env_args, env_kwargs
from cpg import RESULTS
from evaluate import make_rollout, report, run
from hand_env import EPISODE_STEPS, HandEnv

EVAL_EPISODES = 32


def _device_put_replicated(x, devices):
    """Stand-in for jax.device_put_replicated, which JAX 0.12 removed but Brax 0.14.2's PPO
    still calls: one copy per device, stacked on a new leading axis. Single GPU only."""
    assert len(devices) == 1, "stand-in only handles one device"
    return jax.tree.map(lambda a: jax.device_put(jnp.asarray(a)[None], devices[0]), x)


jax.device_put_replicated = _device_put_replicated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test, nothing saved")
    ap.add_argument("--steps", type=float, default=20e6, help="training control steps")
    ap.add_argument("--envs", type=int, default=2048,
                    help="memory allows 4,096+ (1 GB); throughput is flat from ~256 up")
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="starting learning rate; with adaptive KL it then moves within 1e-5..1e-2")
    ap.add_argument("--no-adaptive-kl", action="store_true",
                    help="fixed learning rate instead of Brax's adaptive-KL schedule (target KL "
                         "0.01). A fixed 3e-4 peaked at 2.3M steps, then collapsed")
    ap.add_argument("--entropy", type=float, default=1e-3)
    ap.add_argument("--noise", type=float, default=0.3,
                    help="initial action noise std (before tanh); a first run with 1.0, the "
                         "whole servo range, never learned to walk")
    ap.add_argument("--discount", type=float, default=0.99)
    ap.add_argument("--evals", type=int, default=20)
    ap.add_argument("--name", default="ppo", help="results file name")
    add_env_args(ap)
    args = ap.parse_args()
    unroll, batch, minibatches = 20, 512, 32  # 16,384 x 20 = 327,680 steps per update round
    if args.quick:
        args.steps, args.envs, args.evals = 2 * 64 * 20 * 4, 64, 2
        unroll, batch, minibatches = 20, 32, 4

    env = BraxHandEnv(**env_kwargs(vars(args)))
    curve = []
    start = time.time()
    latest, best = {}, {"distance": -float("inf")}

    def keep_params(step, make_policy, params):
        # Called with the current params just before each eval; progress() then decides
        # whether they are the best so far (by eval distance, on Brax's own eval episodes).
        latest.update(step=step, params=params)

    def progress(step, m):
        row = {"step": step, "seconds": round(time.time() - start, 1),
               "reward": float(m["eval/episode_reward"]),
               "distance": float(m["eval/episode_distance"]),
               "fell": float(m["eval/episode_fell"]),
               "length": float(m["eval/avg_episode_length"])}
        curve.append(row)
        if row["fell"] == 0 and row["distance"] > best["distance"] and "params" in latest:
            best.update(distance=row["distance"], step=step, params=latest["params"])
        print(f"  {step / 1e6:6.2f}M steps, {row['seconds']:6.0f} s: reward {row['reward']:8.1f}, "
              f"distance {row['distance']:.3f} m, fell {row['fell']:.0%}, "
              f"length {row['length']:.0f}", flush=True)

    print(f"PPO: {args.steps / 1e6:.1f}M steps, {args.envs} envs, lr {args.lr}, "
          f"entropy {args.entropy}, discount {args.discount}, initial noise {args.noise}, "
          f"adaptive KL {not args.no_adaptive_kl}, env {env_kwargs(vars(args))}")
    network_factory = functools.partial(ppo_networks.make_ppo_networks,
                                        policy_hidden_layer_sizes=(128,) * 4,
                                        init_noise_std=args.noise)
    make_policy, params, _ = ppo.train(
        environment=env, num_timesteps=int(args.steps), num_envs=args.envs,
        episode_length=EPISODE_STEPS, unroll_length=unroll, batch_size=batch,
        num_minibatches=minibatches, num_updates_per_batch=4, learning_rate=args.lr,
        entropy_cost=args.entropy, discounting=args.discount, reward_scaling=1.0,
        normalize_observations=True, max_grad_norm=1.0,
        learning_rate_schedule=None if args.no_adaptive_kl else "ADAPTIVE_KL", desired_kl=0.01,
        network_factory=network_factory, num_evals=args.evals,
        num_eval_envs=EVAL_EPISODES, deterministic_eval=True, progress_fn=progress,
        policy_params_fn=keep_params, seed=0)
    train_s = time.time() - start
    print(f"  trained in {train_s:.0f} s")

    # Score on the training env, same metrics and episodes as the other methods: the final
    # params, and the best checkpoint by Brax's eval (picked on different episodes).
    def score(p):
        act = make_policy(p, deterministic=True)

        def policy(_, obs, step):
            del step
            return act(obs, jax.random.PRNGKey(0))[0]

        return run(make_rollout(HandEnv(**env_kwargs(vars(args))), policy),
                   jnp.zeros(EVAL_EPISODES),
                   jax.random.PRNGKey(42))

    scores = score(params)
    print(report(f"{args.name} (final)", scores))
    best_scores = None
    if "params" in best:
        best_scores = score(best["params"])
        print(report(f"{args.name} (best, {best['step'] / 1e6:.1f}M steps)", best_scores))

    if args.quick:
        return
    RESULTS.mkdir(exist_ok=True)
    model.save_params(str(RESULTS / f"{args.name}_params.pkl"), params)
    if best_scores is not None:
        model.save_params(str(RESULTS / f"{args.name}_best_params.pkl"), best["params"])
    out = RESULTS / f"{args.name}.json"
    out.write_text(json.dumps({
        "settings": {**vars(args), "unroll": unroll, "batch": batch, "minibatches": minibatches,
                     "policy_layers": [128] * 4, "value_layers": [256] * 5},
        "train_seconds": round(train_s, 1),
        "scores": {"mean": {k: float(v.mean()) for k, v in scores.items()},
                   "std": {k: float(v.std()) for k, v in scores.items()}},
        "best": None if best_scores is None else {
            "step": best["step"],
            "mean": {k: float(v.mean()) for k, v in best_scores.items()},
            "std": {k: float(v.std()) for k, v in best_scores.items()}},
        "curve": curve,
    }, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
