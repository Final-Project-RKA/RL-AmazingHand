import os, time, sys, jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, "/marimo/RL-AmazingHand/src")
from hand_env import HandEnv
print("XLA_FLAGS =", os.environ.get("XLA_FLAGS"), flush=True)
env = HandEnv()
n, T = 1536, 300
reset = jax.jit(jax.vmap(env.reset))
step = jax.jit(jax.vmap(env.step))
acts = jax.random.uniform(jax.random.PRNGKey(1), (T, n, env.action_size), minval=-1, maxval=1)

def roll():
    st = reset(jax.random.split(jax.random.PRNGKey(0), n))
    for t in range(T):
        st = step(st, acts[t])
    return np.asarray(st.obs), np.asarray(st.metrics["fell"])

o1, _ = roll()  # compile + run
t = time.time(); o2, f2 = roll(); dt = time.time() - t
o3, _ = roll()
print(f"steps/s {n * T / dt:,.0f} | fell {f2.mean():.3f} | max|o1-o2| {np.abs(o1 - o2).max():.3e} | max|o2-o3| {np.abs(o2 - o3).max():.3e} | bitwise equal {np.array_equal(o1, o2) and np.array_equal(o2, o3)}", flush=True)
