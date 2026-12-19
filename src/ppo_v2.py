"""PPO, second version: same as ppo.py (kept as-is for runs 1-4) but with the setup fixes for
its collapse into a braced, high-load stance: a smaller action scale (exploration stays near
the standing pose), a posture penalty (bracing costs reward), a seed option, and results saved
at every eval, so a run cut off on the laptop or on Modal still leaves its curve and best
checkpoint.

Otherwise: PPO with Brax, the deep-RL comparison for ARS. Same env, observations, actions, reward and
scoring; the policy is an MLP (4 x 128, swish) with a separate value network (5 x 256), and
actions come from a tanh-squashed Gaussian.

Hyperparameters start from Brax's quadruped (Barkour) PPO setup with 2,048 envs. MJX
throughput is flat from ~256 envs up (about 3,400 control steps/s while training), so more envs
don't train faster, but they give bigger, less noisy batches. BraxHandEnv reports only falls as done;
Brax's EpisodeWrapper marks timeouts as truncation, which PPO's advantage estimate masks out. Scored at the end with the deterministic
policy (the Gaussian's mean) on the same 32 episodes and metrics as the other methods.

    python ppo_v2.py --quick          # smoke test, nothing saved
    python ppo_v2.py --steps 100e6

The env flags are brax_env.add_env_args's, shared with ars.py, with ppo_v2's own defaults
(action scale 0.25, posture 1.0); --restore starts from a saved checkpoint (its observation
normalizer, policy and value network), for staged training. Writes <name>.json (curve and
scores), <name>_params.pkl (final), <name>_best_params.pkl and <name>_best.json (best by eval
distance with no falls; the json holds the settings evaluate_sim2real.py needs), and
<name>_last_params.pkl / <name>_last.json (the newest checkpoint, rewritten at every eval).
"""

import argparse
import functools
import json
import time
from pathlib import Path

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
                    help="initial action noise std (before tanh). Has no effect in Brax 0.14.2: "
                         "its default tanh_normal policy outputs the std from the network and "
                         "ignores init_noise_std (found 2026-12-14); kept so old settings load")
    ap.add_argument("--discount", type=float, default=0.99)
    ap.add_argument("--evals", type=int, default=20)
    add_env_args(ap)
    # ppo_v2's defaults: a small action scale keeps exploration near the standing pose, and the
    # posture penalty makes bracing cost reward.
    ap.set_defaults(action_scale=0.25, w_posture=1.0)
    ap.add_argument("--restore", default=None,
                    help="checkpoint (_params.pkl) to start from; same observation size")
    ap.add_argument("--no-restore-value", action="store_true",
                    help="with --restore, start the value network fresh (new reward)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS), help="results folder")
    ap.add_argument("--name", default="ppo_v2", help="results file name")
    args = ap.parse_args()
    unroll, batch, minibatches = 20, 512, 32  # 16,384 x 20 = 327,680 steps per update round
    if args.quick:
        args.steps, args.envs, args.evals = 2 * 64 * 20 * 4, 64, 2
        unroll, batch, minibatches = 20, 32, 4

    kw = env_kwargs(vars(args))
    env = BraxHandEnv(**kw)
    out_dir = Path(args.out)
    settings = {**vars(args), "unroll": unroll, "batch": batch, "minibatches": minibatches,
                "policy_layers": [128] * 4, "value_layers": [256] * 5}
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
               "length": float(m["eval/avg_episode_length"]),
               "load": float(m["eval/episode_load"]) / max(float(m["eval/avg_episode_length"]), 1),
               "palm": float(m["eval/episode_palm_contact"]) / max(float(m["eval/avg_episode_length"]), 1),
               # each reward term per episode (HandEnv's r_<term> metrics), to see what drives the reward
               **{k.removeprefix("eval/episode_"): float(v) for k, v in m.items()
                  if k.startswith("eval/episode_r_") and not k.endswith("_std")}}
        curve.append(row)
        new_best = row["fell"] == 0 and row["distance"] > best["distance"] and "params" in latest
        if new_best:
            best.update(distance=row["distance"], step=step, params=latest["params"])
        if not args.quick:  # save as we go, so a cut-off run still leaves its curve and best
            out_dir.mkdir(parents=True, exist_ok=True)
            if new_best:
                model.save_params(str(out_dir / f"{args.name}_best_params.pkl"), best["params"])
                (out_dir / f"{args.name}_best.json").write_text(json.dumps({
                    "settings": settings, "note": f"best checkpoint of {args.name} by eval distance",
                    "best_step": step, "best_eval": row}, indent=1))
            if "params" in latest:  # the newest params too: a run stopped early keeps them even if it never had a no-fall eval
                model.save_params(str(out_dir / f"{args.name}_last_params.pkl"), latest["params"])
                (out_dir / f"{args.name}_last.json").write_text(json.dumps({
                    "settings": settings, "note": f"newest checkpoint of {args.name}",
                    "step": step, "eval": row}, indent=1))
            (out_dir / f"{args.name}.json").write_text(json.dumps({
                "settings": settings, "status": "training",
                "best_step": best.get("step"), "curve": curve}, indent=1))
        print(f"  {step / 1e6:6.2f}M steps, {row['seconds']:6.0f} s: reward {row['reward']:8.1f}, "
              f"distance {row['distance']:.3f} m, fell {row['fell']:.0%}, "
              f"length {row['length']:.0f}", flush=True)

    print(f"PPO: {args.steps / 1e6:.1f}M steps, {args.envs} envs, lr {args.lr}, "
          f"entropy {args.entropy}, discount {args.discount}, initial noise {args.noise}, "
          f"adaptive KL {not args.no_adaptive_kl}, action scale {args.action_scale}, "
          f"seed {args.seed}, restore {args.restore}, env {kw}")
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
        policy_params_fn=keep_params, seed=args.seed,
        restore_params=model.load_params(args.restore) if args.restore else None,
        restore_value_fn=not args.no_restore_value)
    train_s = time.time() - start
    print(f"  trained in {train_s:.0f} s")

    # Score on the plain env, same metrics and episodes as the other methods: the final
    # params, and the best checkpoint by Brax's eval (picked on different episodes).
    def score(p):
        act = make_policy(p, deterministic=True)

        def policy(_, obs, step):
            del step
            return act(obs, jax.random.PRNGKey(0))[0]

        return run(make_rollout(HandEnv(**kw), policy), jnp.zeros(EVAL_EPISODES),
                   jax.random.PRNGKey(42))

    scores = score(params)
    print(report(f"{args.name} (final)", scores))
    best_scores = None
    if "params" in best:
        best_scores = score(best["params"])
        print(report(f"{args.name} (best, {best['step'] / 1e6:.1f}M steps)", best_scores))

    if args.quick:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_params(str(out_dir / f"{args.name}_params.pkl"), params)
    out = out_dir / f"{args.name}.json"
    out.write_text(json.dumps({
        "settings": settings, "status": "done",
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
