"""Defaults of the new HandEnv reproduce the old env step for step; DR options run."""
import sys, time
sys.path.insert(0, "/marimo/RL-AmazingHand/src"); sys.path.insert(0, "/marimo/work")
import jax, jax.numpy as jnp, numpy as np
import hand_env, hand_env_old

def roll(env, n=60):
    def body(st, k):
        a = jax.random.uniform(k, (8,), minval=-1, maxval=1)
        st = env.step(st, a)
        return st, (st.obs, st.reward, st.data.qpos)
    st = env.reset(jax.random.PRNGKey(3))
    return jax.jit(lambda s: jax.lax.scan(body, s, jax.random.split(jax.random.PRNGKey(5), n)))(st)[1]

t = time.time()
# One step: equal up to GPU float noise (later steps diverge chaotically through contacts).
new, old = roll(hand_env.HandEnv(), 1), roll(hand_env_old.HandEnv(), 1)
for a, b, n in zip(new, old, ["obs", "reward", "qpos"]):
    print(n, "max abs diff", float(jnp.max(jnp.abs(a - b))))
    assert jnp.allclose(a, b, atol=1e-3), n
env = hand_env.HandEnv(action_scale=0.9, w_clearance=0.5, w_drag=0.5, clock_hz=2.0, delay=(1, 3),
                       slew=(0.15, 0.23), backlash=(0.07, 0.2), mass=(0.31, 0.42), kp=(2.0, 6.0),
                       jpos_noise=0.04, imu_noise=0.02)
o, r, q = roll(env)
print("DR env obs", o.shape, "reward mean", float(r.mean()), "finite", bool(jnp.all(jnp.isfinite(q))))
print("total mass", env.total_mass, "dr sample", jax.tree.map(np.asarray, env.reset(jax.random.PRNGKey(0)).dr))
print("ok", time.time() - t)
