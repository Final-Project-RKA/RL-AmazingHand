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
    gravity = np.asarray(still.obs[:, :3])
    assert np.allclose(np.linalg.norm(gravity, axis=1), 1, atol=1e-3), "gravity not a unit vector"
    assert np.all(gravity[:, 2] < -0.8), "gravity should point mostly down the IMU's -z when standing"
    assert not bool(still.metrics["palm_contact"].any()), "palm touches the floor when standing"
    print(f"standing: gravity in IMU frame {gravity.mean(0).round(3)}, "
          f"last-step drift {float(jnp.abs(still.metrics['distance']).max()) * 1e3:.3f} mm, "
          f"load {float(still.metrics['load'].mean()):.2f}")

    # Small random actions: everything must stay finite.
    start = time.time()
    total = jnp.zeros(BATCH)
    sums = {k: jnp.zeros(BATCH) for k in state.metrics}
    alive = jnp.ones(BATCH)  # count each copy only until it ends (no resets here)
    for i in range(STEPS):
        key, sub = jax.random.split(key)
        action = ACTION_NOISE * jax.random.normal(sub, (BATCH, env.action_size))
        state = step(state, action)
        total += alive * state.reward
        sums = {k: sums[k] + alive * state.metrics[k] for k in sums}
        alive = alive * ~state.done
    jax.block_until_ready(state.obs)
    elapsed = time.time() - start
    assert np.all(np.isfinite(np.asarray(state.obs))), "observation not finite"
    assert np.all(np.isfinite(np.asarray(state.data.qpos))), "simulation diverged"
    print(f"random action: {int(state.done.sum())}/{BATCH} ended, "
          f"mean return {float(total.mean()):.2f}, {BATCH * STEPS / elapsed:,.0f} policy steps/s")
    print("random action metrics (mean per copy, summed until it ends): "
          + ", ".join(f"{k} {float(v.mean()):.3f}" for k, v in sums.items()))
    print("OK")


if __name__ == "__main__":
    main()
