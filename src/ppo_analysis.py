"""Analysis helpers for notebook/ppo_sim2real.ipynb: rollouts that record every step of a
trained policy in a chosen condition, observation shuffling for permutation importance, and
the policy's sensitivity to each observation group.

Policies are loaded as in evaluate_sim2real.py (results file name, e.g. "abl_C2" or
"ppo_v3/v3_scratch_s0_best"); a condition is a dict of HandEnv settings (randomization ranges),
which replaces the policy's training randomization.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

import evaluate_sim2real as es
from evaluate import summarize
from hand_env import CONTROL_DT, EPISODE_STEPS, METRICS, TIP_RADIUS, HandEnv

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


_RECORDS = {}  # (policy kind, env settings, steps, shuffling?, obs_fn) -> jitted rollout, as in es.evaluate


def record(name: str, condition: dict, episodes: int = es.EPISODES, key: int = es.EVAL_KEY,
           steps: int = EPISODE_STEPS, shuffle: tuple[slice, np.ndarray] | None = None,
           obs_fn=None):
    """Run `episodes` episodes and keep every step. shuffle = (obs slice, bank of observations):
    the policy sees that slice taken from a random row of the bank at each step (the rest of
    its observation and the physics are untouched), for permutation importance. obs_fn(obs)
    changes what the policy sees in the same way (a sensor fault: sign, unit, offset).

    Returns (scores per episode, records with a leading (episode, step) shape)."""
    env, policy, params = make_env(name, condition)
    params = jax.tree.map(lambda x: x[:min(episodes, x.shape[0])], params)
    home = env.home_ctrl
    # Bank (fixed 4096 rows) and slice mask are arguments, so every group and policy shares one compile.
    bank, mask = jnp.zeros((1, env.obs_size)), jnp.zeros(env.obs_size, bool)
    if shuffle is not None:
        rows = np.random.default_rng(0).choice(len(shuffle[1]), 4096)
        bank, mask = jnp.asarray(shuffle[1][rows]), mask.at[shuffle[0]].set(True)

    def one(p, k, bank, mask):
        k_reset, k_perm = jax.random.split(k)

        def body(carry, _):
            st, alive, kp = carry
            kp, ks = jax.random.split(kp)
            obs = st.obs
            if shuffle is not None:
                row = bank[jax.random.randint(ks, (), 0, bank.shape[0])]
                obs = jnp.where(mask, row, obs)
            if obs_fn is not None:
                obs = obs_fn(obs)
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
    settings = es.load(name)[0]
    kw = repr(sorted({**es.ideal_kwargs(settings), **condition}.items()))
    run = _RECORDS.setdefault((es.kind(name, settings), kw, steps, shuffle is None, obs_fn),
                              jax.jit(jax.vmap(one, in_axes=(0, 0, None, None))))
    rec = jax.tree.map(np.asarray, run(params, keys, bank, mask))
    # This episode's randomization draws (the reset inside one() makes the same ones).
    draws = _RECORDS.setdefault(("dr", kw), jax.jit(jax.vmap(lambda k: env.reset(jax.random.split(k)[0]).dr)))
    rec["dr"] = jax.tree.map(np.asarray, draws(keys))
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


def gait_table(name: str, condition: dict, episodes: int = 128) -> np.ndarray:
    """(period, 8): the policy's mean command at each step of its clock period, over the upright
    steps of `episodes` episodes in `condition`. Replayed open loop it needs no sensors."""
    settings, _, _ = es.load(name)
    period = round(1 / (es.ideal_kwargs(settings)["clock_hz"] * CONTROL_DT))
    _, rec = record(name, condition, episodes)
    up = rec["alive"] > 0
    phase = np.arange(rec["action"].shape[1]) % period
    return np.stack([rec["action"][:, phase == k][up[:, phase == k]].mean(0)
                     for k in range(period)])


def save_gait_table(name: str, condition: dict, episodes: int = 128) -> str:
    """Write <name>_ol_table.npy and <name>_ol.json (the policy's settings); returns the
    results name "<name>_ol" that evaluate_sim2real.load plays back open loop."""
    out = f"{name}_ol"
    np.save(es.RESULTS / f"{out}_table.npy", gait_table(name, condition, episodes))
    settings = json.loads((es.RESULTS / f"{name}.json").read_text())["settings"]
    (es.RESULTS / f"{out}.json").write_text(json.dumps({
        "settings": settings, "note": f"open-loop gait table of {name}: mean command per clock "
        f"step over {episodes} episodes in {condition}"}, indent=1))
    return out
