import sys
sys.path.insert(0, "/marimo/RL-AmazingHand/src"); sys.path.insert(0, "/marimo/work")
import jax, jax.numpy as jnp, numpy as np
import hand_env, hand_env_old
n_, o_ = hand_env.HandEnv(), hand_env_old.HandEnv()
k = jax.random.PRNGKey(3)
sn, so = jax.jit(n_.reset)(k), jax.jit(o_.reset)(k)
print("reset obs diff", float(jnp.abs(sn.obs - so.obs).max()), "ctrl diff", float(jnp.abs(sn.data.ctrl - so.data.ctrl).max()))
fn, fo = jax.jit(n_.step), jax.jit(o_.step)
for i, kk in enumerate(jax.random.split(jax.random.PRNGKey(5), 8)):
    a = jax.random.uniform(kk, (8,), minval=-1, maxval=1)
    sn, so = fn(sn, a), fo(so, a)
    d = np.abs(np.asarray(sn.obs - so.obs))
    print(i, "obs", d.max(), np.argmax(d), "ctrl", float(jnp.abs(sn.data.ctrl - so.data.ctrl).max()), "qpos", float(jnp.abs(sn.data.qpos - so.data.qpos).max()), "rew", float(sn.reward - so.reward))
