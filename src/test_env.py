"""Run the MJX environment with random actions in parallel and check it stays sane."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from hand_env import HandEnv

BATCH = 256
STEPS = 100  # policy steps (2 s)
ACTION_NOISE = 0.2


def main() -> None:
    env = HandEnv()
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))

    key = jax.random.PRNGKey(0)
    state = reset(jax.random.split(key, BATCH))
    print("obs:", state.obs.shape, "actions:", env.action_size, "device:", jax.devices()[0])

    # Zero action holds the home pose: no copy should fall.
    start = time.time()
    still = state
    for _ in range(STEPS):
        still = step(still, jnp.zeros((BATCH, env.action_size)))
    jax.block_until_ready(still.obs)
    print(f"zero action: {int(still.done.sum())}/{BATCH} ended, "
          f"mean reward {float(still.reward.mean()):.3f} ({time.time() - start:.1f} s incl. compile)")
    assert not bool(still.done.any()), "hand fell with zero action"

    # Small random actions: everything must stay finite.
    start = time.time()
    total = jnp.zeros(BATCH)
    for i in range(STEPS):
        key, sub = jax.random.split(key)
        action = ACTION_NOISE * jax.random.normal(sub, (BATCH, env.action_size))
        state = step(state, action)
        total += state.reward
    jax.block_until_ready(state.obs)
    elapsed = time.time() - start
    assert np.all(np.isfinite(np.asarray(state.obs))), "observation not finite"
    assert np.all(np.isfinite(np.asarray(state.data.qpos))), "simulation diverged"
    print(f"random action: {int(state.done.sum())}/{BATCH} ended, "
          f"mean return {float(total.mean()):.2f}, {BATCH * STEPS / elapsed:,.0f} policy steps/s")
    print("OK")


if __name__ == "__main__":
    main()
