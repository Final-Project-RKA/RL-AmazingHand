"""Behaviour-clone a CPG gait into a fresh PPO network, as a starting point for
ppo_v2.py --restore.

Why: with 8-18 deg of slack, PPO from scratch never found a gait (notebook ppo_sim2real, round
1). It learned to brace instead: commands held near tanh saturation, which hides its own
exploration noise from the slack-prone servos at a large posture cost. A CPG gait with strokes
bigger than the slack does walk there, so the network first learns to output that gait from
the observations it will see in training (the clock gives the phase), and PPO then starts from
walking and only has to improve it.

The saved file is (observation normalizer, policy, value) like a PPO checkpoint; the value
network is untrained, so restore it with ppo_v2.py --restore <file> --no-restore-value.

    python ppo_prior.py --gait '{"pattern": "pairs", "freq": 2.0, ...}' --clock 2.0 \
        --action-scale 0.55 <same env flags as the PPO run> --out ../results/ppo_v3/prior_params.pkl
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax.io import model
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo import networks as ppo_networks

import cpg
from brax_env import add_env_args, env_kwargs
from evaluate import make_rollout, report, run
from hand_env import ACTION_SCALE, EPISODE_STEPS, HandEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    add_env_args(ap)
    ap.add_argument("--gait", required=True, help="CPG gait as JSON (cpg.py's keys)")
    ap.add_argument("--episodes", type=int, default=256, help="CPG episodes to collect")
    ap.add_argument("--explore", type=float, default=0.1,
                    help="action noise added while collecting, so nearby states are covered")
    ap.add_argument("--noise", type=float, default=0.15,
                    help="policy std (before tanh) to start PPO with. Brax 0.14's tanh_normal policy "
                         "outputs its std from the network (init_noise_std is ignored), so the std "
                         "outputs are cloned to this value too")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    kw = env_kwargs(vars(args))
    env = HandEnv(**kw)
    gait = json.loads(args.gait)
    gait["side"] = tuple(gait["side"])
    gp = cpg.to_params([gait] * args.episodes)

    def target(p, step):
        # The CPG's motor angles, in this env's action units.
        return jnp.clip(cpg.policy(p, None, step) * ACTION_SCALE / env.action_scale, -1.0, 1.0)

    def collect(p, key):
        def body(carry, _):
            st, k = carry
            k, kn = jax.random.split(k)
            t = target(p, st.step)
            a = jnp.clip(t + args.explore * jax.random.normal(kn, t.shape), -1, 1)
            return (env.step(st, a), k), (st.obs, t, st.done)

        _, out = jax.lax.scan(body, (env.reset(key), key), None, length=EPISODE_STEPS)
        return out

    keys = jax.random.split(jax.random.PRNGKey(0), args.episodes)
    obs, tgt, done = jax.jit(jax.vmap(collect))(gp, keys)
    alive = np.asarray(jnp.cumsum(done, axis=1) == 0)  # steps before the first fall
    obs, tgt = np.asarray(obs)[alive], np.asarray(tgt)[alive]
    print(f"collected {len(obs):,} steps ({alive.mean():.0%} of steps before a fall)")

    nets = ppo_networks.make_ppo_networks(
        env.obs_size, env.action_size, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(128,) * 4)
    norm = running_statistics.init_state(specs.Array((env.obs_size,), jnp.dtype("float32")))
    norm = running_statistics.update(norm, jnp.asarray(obs))
    kp, kv = jax.random.split(jax.random.PRNGKey(1))
    policy, value = nets.policy_network.init(kp), nets.value_network.init(kv)
    mode = nets.parametric_action_distribution.mode
    n = env.action_size

    def loss(p, o, t):
        logits = nets.policy_network.apply(norm, p, o)
        std = jax.nn.softplus(logits[..., n:]) + 0.001  # as NormalTanhDistribution
        return jnp.mean((mode(logits) - t) ** 2) + jnp.mean((std - args.noise) ** 2)

    opt = optax.adam(1e-3)
    state = opt.init(policy)

    @jax.jit
    def update(p, s, key):
        idx = jax.random.randint(key, (4096,), 0, len(obs))
        l, g = jax.value_and_grad(loss)(p, jnp.asarray(obs)[idx], jnp.asarray(tgt)[idx])
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    key = jax.random.PRNGKey(2)
    for i in range(args.iters):
        key, k = jax.random.split(key)
        policy, state, l = update(policy, state, k)
        if i % 1000 == 0 or i == args.iters - 1:
            print(f"  iter {i}: mse {float(l):.4f}")
    o, t = jnp.asarray(obs[:20000]), jnp.asarray(tgt[:20000])
    logits = nets.policy_network.apply(norm, policy, o)
    resid = float(jnp.mean((mode(logits) - t) ** 2))
    std = jax.nn.softplus(logits[..., n:]) + 0.001
    print(f"fit: mse {resid:.4f}, target variance {float(tgt.var()):.4f}, "
          f"R2 {1 - resid / float(tgt.var()):.3f}, policy std {float(std.mean()):.3f}")

    params = (norm, policy, value)
    act = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    clone = lambda _, o, s: act(o, jax.random.PRNGKey(0))[0]
    gp32 = jax.tree.map(lambda x: x[:32], gp)
    print(report("CPG", run(make_rollout(env, lambda p, o, s: target(p, s)), gp32, jax.random.PRNGKey(42))))
    print(report("clone", run(make_rollout(env, clone), jnp.zeros(32), jax.random.PRNGKey(42))))
    model.save_params(args.out, params)
    # Settings beside the checkpoint, so evaluate_sim2real.load("<name>") can score the prior.
    meta = args.out.removesuffix("_params.pkl") + ".json"
    with open(meta, "w") as f:
        json.dump({"settings": {**vars(args), "policy_layers": [128] * 4},
                   "fit": {"mse": resid, "r2": 1 - resid / float(tgt.var()), "steps": len(obs)}}, f, indent=1)
    print("saved", args.out, meta)


if __name__ == "__main__":
    main()
