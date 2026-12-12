
import time, jax, jax.numpy as jnp, sys
sys.path.insert(0, "/marimo/RL-AmazingHand/src")
from hand_env import HandEnv
t0 = time.time()
env = HandEnv()
print("nu", env.action_size, "obs", env.obs_size, "substeps", env.substeps, flush=True)
for n in (256, 1024, 4096, 8192):
    st = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    step = jax.jit(jax.vmap(env.step))
    a = jnp.zeros((n, env.action_size))
    tc = time.time(); st = step(st, a); jax.block_until_ready(st.obs); tc = time.time() - tc
    t = time.time()
    for _ in range(50): st = step(st, a)
    jax.block_until_ready(st.obs)
    dt = time.time() - t
    print(n, "envs:", round(50 * n / dt), "steps/s; compile", round(tc), "s; fell", float(st.metrics["fell"].mean()), flush=True)
print("total", round(time.time() - t0), flush=True)
