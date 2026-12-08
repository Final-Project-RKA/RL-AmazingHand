"""Score any policy on the env's fixed metrics, so every method is compared the same way.

A policy is a pure function policy(params, obs, step) -> action. params is a pytree with
one entry per episode along axis 0, so many policies (or one, repeated) run at once.
"""

import jax
import jax.numpy as jnp
import numpy as np

from hand_env import CONTROL_DT, EPISODE_STEPS, METRICS, HandEnv

CHUNK = 512  # episodes run in parallel at once; throughput is flat above about 256


def make_rollout(env: HandEnv, policy, steps: int = EPISODE_STEPS):
    """Return a jitted function (params, keys) -> per-episode metric sums.

    Each episode runs until it ends (fall or timeout) or for `steps` policy steps. Metrics
    are summed over the steps before it ended; "steps" counts those steps."""

    def one(params, key):
        def body(carry, _):
            state, sums, alive = carry
            state = env.step(state, policy(params, state.obs, state.step))
            step_metrics = {**state.metrics, "steps": jnp.ones(())}
            sums = {k: sums[k] + alive * step_metrics[k] for k in sums}
            return (state, sums, alive * ~state.done), None

        sums = {k: jnp.zeros(()) for k in (*METRICS, "steps")}
        (_, sums, _), _ = jax.lax.scan(body, (env.reset(key), sums, jnp.ones(())), None,
                                       length=steps)
        return sums

    return jax.jit(jax.vmap(one))


def run(rollout, params, key: jax.Array) -> dict[str, np.ndarray]:
    """Run one episode per entry of params, in chunks, and summarize each episode."""
    n = jax.tree.leaves(params)[0].shape[0]
    keys = jax.random.split(key, n)
    out = []
    for i in range(0, n, CHUNK):
        idx = np.arange(i, i + CHUNK) % n  # pad the last chunk so shapes stay the same
        chunk = rollout(jax.tree.map(lambda x: x[idx], params), keys[idx])
        out.append(jax.tree.map(np.asarray, chunk))
    sums = {k: np.concatenate([o[k] for o in out])[:n] for k in out[0]}
    return summarize(sums)


def summarize(sums: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-episode scores. These are what the report compares across methods."""
    steps = np.maximum(sums["steps"], 1)
    return {
        "distance": sums["distance"],  # m walked along +x before the episode ended
        "speed": sums["distance"] / (steps * CONTROL_DT),  # m/s while alive
        "fell": sums["fell"],  # 1 if the episode ended in a fall
        "palm_contact": sums["palm_contact"] / steps,  # fraction of steps
        "load": sums["load"] / steps,  # mean servo load, fraction of the force limit
        "seconds": sums["steps"] * CONTROL_DT,
    }


def report(name: str, scores: dict[str, np.ndarray]) -> str:
    """One line: mean ± std over episodes."""
    def ms(k, fmt):
        return f"{k} {scores[k].mean():{fmt}} ± {scores[k].std():{fmt}}"
    return (f"{name}: {ms('distance', '.3f')} m, {ms('speed', '.4f')} m/s, "
            f"fell {scores['fell'].mean():.0%}, palm contact {scores['palm_contact'].mean():.1%}, "
            f"load {scores['load'].mean():.2f}, {len(scores['fell'])} episodes")
