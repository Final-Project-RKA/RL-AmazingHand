"""Analysis helpers for notebook/ppo_sim2real.ipynb: rollouts that record every step of a
trained policy in a chosen condition, observation shuffling for permutation importance, and
the policy's sensitivity to each observation group.

Policies are loaded as in evaluate_sim2real.py (results file name, e.g. "abl_C2" or
"ppo_v3/v3_scratch_s0_best"); a condition is a dict of HandEnv settings (randomization ranges),
which replaces the policy's training randomization.
"""

import jax
import jax.numpy as jnp
import numpy as np

import evaluate_sim2real as es
from evaluate import summarize
from hand_env import EPISODE_STEPS, METRICS, TIP_RADIUS, HandEnv

# Observation layout (HandEnv._obs); the clock is only there for policies trained with one.
OBS_GROUPS = {"gravity": slice(0, 3), "gyro": slice(3, 6), "acc": slice(6, 9),
              "jpos": slice(9, 17), "jvel": slice(17, 25), "last_action": slice(25, 33),
              "command": slice(33, 34), "clock": slice(34, 36)}


def groups(obs_size: int) -> dict[str, slice]:
    return {k: v for k, v in OBS_GROUPS.items() if v.stop <= obs_size}


def make_env(name: str, condition: dict) -> tuple[HandEnv, object, object]:
    """(env, policy, params batched over es.EPISODES) for a run in a condition."""
    settings, policy, params = es.load(name)
    return HandEnv(**{**es.ideal_kwargs(settings), **condition}), policy, params


def record(name: str, condition: dict, episodes: int = es.EPISODES, key: int = es.EVAL_KEY,
           steps: int = EPISODE_STEPS, shuffle: tuple[slice, np.ndarray] | None = None):
    """Run `episodes` episodes and keep every step. shuffle = (obs slice, bank of observations):
    the policy sees that slice taken from a random row of the bank at each step (the rest of
    its observation and the physics are untouched), for permutation importance.

    Returns (scores per episode, records with a leading (episode, step) shape)."""
    env, policy, params = make_env(name, condition)
    params = jax.tree.map(lambda x: x[:min(episodes, x.shape[0])], params)
    home = env.home_ctrl
    bank = None if shuffle is None else jnp.asarray(shuffle[1])

    def one(p, k):
        k_reset, k_perm = jax.random.split(k)

        def body(carry, _):
            st, alive, kp = carry
            kp, ks = jax.random.split(kp)
            obs = st.obs
            if bank is not None:
                row = bank[jax.random.randint(ks, (), 0, bank.shape[0])]
                obs = obs.at[shuffle[0]].set(row[shuffle[0]])
            a = jnp.clip(policy(p, obs, st.step), -1.0, 1.0)
            nxt = env.step(st, a)
            s = nxt.data.sensordata
            rec = {**nxt.metrics, "alive": alive, "obs": st.obs, "action": a,
                   "joint": s[env.s_jpos] - home,  # finger joint angle
                   "servo": nxt.servo - home,  # servo shaft target after delay and speed limit
                   "ctrl": nxt.data.ctrl - home,  # joint target after the slack
                   "clear": nxt.data.site_xpos[env.tip_sites][:, 2] - TIP_RADIUS,
                   "lean": -nxt.data.site_xmat[env.imu_site][2, 0],
                   "up_z": s[env.s_up][2], "palm_z": s[env.s_palm_pos][2],
                   "reward": nxt.reward}
            return (nxt, alive * ~nxt.done, kp), rec

        _, rec = jax.lax.scan(body, (env.reset(k_reset), jnp.ones(()), k_perm), None,
                              length=steps)
        return rec

    keys = jax.random.split(jax.random.PRNGKey(key), max(episodes, es.EPISODES))[:episodes]
    if episodes > es.EPISODES:  # params are batched over es.EPISODES; reuse them cyclically
        params = jax.tree.map(lambda x: x[np.arange(episodes) % x.shape[0]], params)
    rec = jax.tree.map(np.asarray, jax.jit(jax.vmap(one))(params, keys))
    # This episode's randomization draws (the reset inside one() makes the same ones).
    rec["dr"] = jax.tree.map(np.asarray, jax.jit(jax.vmap(
        lambda k: env.reset(jax.random.split(k)[0]).dr))(keys))
    alive = rec["alive"]
    sums = {k: (rec[k] * alive).sum(1) for k in METRICS}
    sums["steps"] = alive.sum(1)
    return summarize(sums), rec


def scores(name: str, condition: dict, episodes: int = es.EPISODES) -> dict[str, np.ndarray]:
    """evaluate_sim2real's per-episode scores (distance, fell, load, clearance, rhythm...)."""
    return es.evaluate(name, condition, episodes)["scores"]


def sensitivity(name: str, obs: np.ndarray) -> dict[str, float]:
    """Mean |d action / d observation group| x the group's spread over `obs` (N, obs_size):
    how much the policy's command moves when that group moves by its typical amount. Uses
    the deterministic policy (the Gaussian's mean, after tanh) and its own normalization."""
    _, policy, params = es.load(name)
    p = jax.tree.map(lambda x: x[0], params)
    jac = jax.jit(jax.vmap(jax.jacfwd(lambda o: policy(p, o, 0))))(jnp.asarray(obs))
    jac = np.abs(np.asarray(jac))  # (N, action, obs)
    spread = obs.std(0)
    return {g: float((jac[:, :, sl] * spread[sl]).sum(-1).mean())
            for g, sl in groups(obs.shape[1]).items()}
