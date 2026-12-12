"""Tools for the Q-learning XAI notebook (notebook/q_learning.ipynb).

Same MDP and update rule as q_learning.py. Adds what the analysis needs:

- several independent Q-tables trained at once (seeds x state variants), with Q snapshots,
  visit counts and per-decision diagnostics. The IMU part of the state can be switched off
  (gait-only ablation). Seed 0 with the IMU on follows the same random stream as q_learning.py.
- one rollout function for every evaluation. Each episode is described by an "item": which
  Q-table to follow, the bins, the state variant, the starting gait, forced actions (for
  "always keep", fixed gaits and branch rollouts) and which state features to replace by a
  random draw (permutation importance). Every decision is recorded.

All shapes are fixed (Q bank size, chunk size), so each function compiles once.
"""

import jax
import jax.numpy as jnp
import numpy as np

from evaluate import summarize
from q_learning import (ALPHA, EPS_END, EPS_START, GAMMA, N_ACTIONS, N_DECISIONS, N_ENVS,
                        N_STATES, RADICES, apply_action, imu_features, make_segment, zero_sums)

N_DIMS = len(RADICES)
DIM_NAMES = ["gravity_x", "gravity_y", "gyro", "freq", "stroke", "bias"]
MAX_LEVELS = max(RADICES)
START_BINS = np.array([[0.24, 0.31], [-0.13, -0.06], [0.6, 1.1]])  # q_learning.calibrate_bins


def state_dims(obs: jax.Array, gait_idx: jax.Array, bins: jax.Array) -> jax.Array:
    """The six state coordinates: three IMU bins and the three gait levels."""
    feats = imu_features(obs)
    imu = jnp.stack([jnp.digitize(feats[i], bins[i]) for i in range(3)])
    return jnp.concatenate([imu.astype(jnp.int32), gait_idx.astype(jnp.int32)])


def seen_dims(dims: jax.Array, use_imu: jax.Array) -> jax.Array:
    """What the agent sees. The gait-only variant (use_imu=0) zeroes the three IMU bins."""
    mask = jnp.concatenate([jnp.full(3, use_imu, jnp.int32), jnp.ones(3, jnp.int32)])
    return dims * mask


def encode(dims: jax.Array) -> jax.Array:
    """Same mixed-radix index as q_learning.discretize."""
    idx = jnp.zeros((), dtype=jnp.int32)
    for i, radix in enumerate(RADICES):
        idx = idx * radix + dims[i]
    return idx


def decode(idx) -> np.ndarray:
    """State index (any shape) -> (..., 6) coordinates, in numpy."""
    idx = np.asarray(idx).astype(np.int64).copy()
    out = np.zeros(idx.shape + (N_DIMS,), dtype=np.int64)
    for i in reversed(range(N_DIMS)):
        out[..., i] = idx % RADICES[i]
        idx //= RADICES[i]
    return out


def encode_np(dims) -> np.ndarray:
    dims = np.asarray(dims, dtype=np.int64)
    idx = np.zeros(dims.shape[:-1], dtype=np.int64)
    for i, radix in enumerate(RADICES):
        idx = idx * radix + dims[..., i]
    return idx


# ---------------------------------------------------------------- training

def make_trainer(env, base: dict, levels: dict, snap_every: int, n_decisions: int,
                 n_envs: int = N_ENVS, alpha: float = ALPHA, gamma: float = GAMMA,
                 eps: tuple[float, float] = (EPS_START, EPS_END)):
    """Return (init, chunk), both jitted and vmapped over runs.

    init(keys, use_imu) -> carry for R runs.
    chunk(carry, c, bins, use_imu) -> carry, (q, visits, stats): snap_every decisions per
    run, starting at decision c * snap_every. The update is q_learning.train's, step for step.
    """
    segment = jax.vmap(make_segment(env, base, levels))
    v_reset = jax.vmap(env.reset)
    v_apply = jax.vmap(apply_action)

    def init_one(key):
        key, k_init = jax.random.split(key)
        return (jnp.zeros((N_STATES, N_ACTIONS)), jnp.zeros((N_STATES, N_ACTIONS)),
                v_reset(jax.random.split(k_init, n_envs)), jnp.zeros(n_envs),
                jnp.tile(levels["init"], (n_envs, 1)), key)

    def chunk_one(carry, c, bins, use_imu):
        def obs_state(obs, gait_idx):
            return jax.vmap(lambda o, g: encode(seen_dims(state_dims(o, g, bins), use_imu)))(
                obs, gait_idx)

        def train_step(carry, t):
            q, visits, st, cycles, gait_idx, key = carry
            key, k_eps, k_act, k_rst = jax.random.split(key, 4)
            s = obs_state(st.obs, gait_idx)
            e = eps[0] + (eps[1] - eps[0]) * t / max(n_decisions - 1, 1)
            greedy = jnp.argmax(q[s], axis=-1)
            rand_act = jax.random.randint(k_act, (n_envs,), 0, N_ACTIONS)
            explore = jax.random.uniform(k_eps, (n_envs,)) < e
            actions = jnp.where(explore, rand_act, greedy)

            gait_idx = v_apply(gait_idx, actions)
            sums = jax.tree.map(lambda x: jnp.zeros((n_envs,)), zero_sums())
            st, cycles, alive, sums, rewards, fells = segment(st, cycles, gait_idx,
                                                              jnp.ones(n_envs), sums)
            s_next = obs_state(st.obs, gait_idx)
            targets = rewards + gamma * jnp.max(q[s_next], axis=-1) * ~fells
            td = targets - q[s, actions]
            counts = jnp.zeros_like(q).at[s, actions].add(1.0)
            td_sum = jnp.zeros_like(q).at[s, actions].add(td)
            q = q + alpha * td_sum / jnp.maximum(counts, 1.0)
            visits = visits + counts

            done = alive == 0
            fresh = v_reset(jax.random.split(k_rst, n_envs))
            st = jax.tree.map(
                lambda r, x: jnp.where(done.reshape((-1,) + (1,) * (r.ndim - 1)), r, x), fresh, st)
            cycles = jnp.where(done, 0.0, cycles)
            gait_idx = jnp.where(done[:, None], levels["init"], gait_idx)

            n_exp = jnp.maximum(explore.sum(), 1)
            n_grd = jnp.maximum((~explore).sum(), 1)
            stats = {
                "reward": rewards.mean(),
                "reward_greedy": jnp.sum(rewards * ~explore) / n_grd,
                "reward_explore": jnp.sum(rewards * explore) / n_exp,
                "explore": explore.mean(),
                "eps": jnp.asarray(e, jnp.float32),
                "fell": fells.mean(),
                "distance": sums["distance"].mean(),
                "abs_td": jnp.abs(td).mean(),
                "td": td.mean(),
                "action_share": jnp.zeros(N_ACTIONS).at[actions].add(1.0) / n_envs,
                "freq_level": jnp.zeros(RADICES[3]).at[gait_idx[:, 0]].add(1.0) / n_envs,
            }
            return (q, visits, st, cycles, gait_idx, key), stats

        carry, stats = jax.lax.scan(train_step, carry, c * snap_every + jnp.arange(snap_every))
        return carry, (carry[0], carry[1], stats)

    init = jax.jit(jax.vmap(init_one))
    chunk = jax.jit(jax.vmap(chunk_one, in_axes=(0, None, None, 0)))
    return init, chunk


# ---------------------------------------------------------------- rollouts

def make_rollout(env, base: dict, levels: dict, n_decisions: int = N_DECISIONS):
    """Return rollout(q_bank, items) -> (metric sums, per-decision trace), jitted and
    vmapped over items. q_bank is (P, N_STATES, N_ACTIONS); item["pid"] picks the table."""
    segment = make_segment(env, base, levels)

    def one(q_bank, item):
        q = q_bank[item["pid"]]

        def decide(carry, t):
            st, cycles, gait_idx, alive, sums, key = carry
            key, k_perm = jax.random.split(key)
            feats = imu_features(st.obs)
            dims = state_dims(st.obs, gait_idx, item["bins"])
            seen = seen_dims(dims, item["use_imu"])
            draws = jax.random.categorical(k_perm, jnp.log(item["marg"] + 1e-12), axis=-1)
            seen = jnp.where(item["perm"], draws.astype(jnp.int32), seen)
            s = encode(seen)
            q_row = q[s]
            forced = item["force"][t]
            act = jnp.where(forced >= 0, forced, jnp.argmax(q_row))
            gait_idx = apply_action(gait_idx, act)
            d0, l0, phase = sums["distance"], sums["load"], cycles  # CPG phase at the decision
            st, cycles, alive_next, sums, rew, fell = segment(st, cycles, gait_idx, alive, sums)
            trace = {"feats": feats, "dims": dims, "s": s, "q": q_row, "act": act, "phase": phase,
                     "gait": gait_idx, "reward": rew, "fell": fell, "alive": alive,
                     "alive_after": alive_next, "distance": sums["distance"] - d0,
                     "load": sums["load"] - l0}
            return (st, cycles, gait_idx, alive_next, sums, key), trace

        key = item["key"]
        init = (env.reset(key), jnp.zeros(()), item["init_gait"], jnp.ones(()), zero_sums(),
                jax.random.fold_in(key, 7))
        (_, _, _, _, sums, _), trace = jax.lax.scan(decide, init, jnp.arange(n_decisions))
        return sums, trace

    return jax.jit(jax.vmap(one, in_axes=(None, 0)))


def make_items(n: int, keys, *, pid=0, bins=START_BINS, use_imu=1, init_gait=(3, 1, 1),
               force=None, perm=None, marg=None, n_decisions: int = N_DECISIONS) -> dict:
    """Batch of n episode descriptions. Scalars and single rows are broadcast to n."""
    def rows(x, shape, dtype):
        x = np.asarray(x, dtype=dtype)
        return np.broadcast_to(x, (n,) + shape).copy()

    if force is None:
        force = -1
    if perm is None:
        perm = np.zeros(N_DIMS, bool)
    if marg is None:
        marg = np.ones((N_DIMS, MAX_LEVELS)) / MAX_LEVELS
    return {
        "pid": rows(pid, (), np.int32),
        "bins": rows(bins, (3, 2), np.float32),
        "use_imu": rows(use_imu, (), np.int32),
        "init_gait": rows(init_gait, (3,), np.int32),
        "force": rows(force, (n_decisions,), np.int32),
        "perm": rows(perm, (N_DIMS,), bool),
        "marg": rows(marg, (N_DIMS, MAX_LEVELS), np.float32),
        "key": np.asarray(keys, dtype=np.uint32).reshape(n, 2),
    }


def concat_items(*batches: dict) -> dict:
    return {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}


def run_items(rollout, q_bank, items: dict, chunk: int) -> tuple[dict, dict]:
    """Run every item in fixed-size chunks (the last chunk is padded). Returns per-episode
    scores (evaluate.summarize) and the per-decision trace, both as numpy arrays."""
    n = len(items["pid"])
    q_bank = jnp.asarray(q_bank)
    sums_out, trace_out = [], []
    for i in range(0, n, chunk):
        idx = np.arange(i, i + chunk) % n
        sums, trace = rollout(q_bank, {k: jnp.asarray(v[idx]) for k, v in items.items()})
        sums_out.append(jax.tree.map(np.asarray, sums))
        trace_out.append(jax.tree.map(np.asarray, trace))
    sums = {k: np.concatenate([s[k] for s in sums_out])[:n] for k in sums_out[0]}
    trace = {k: np.concatenate([t[k] for t in trace_out])[:n] for k in trace_out[0]}
    return summarize(sums), trace


# ---------------------------------------------------------------- analysis helpers (numpy)

def discounted_return(rewards: np.ndarray, start: int, horizon: int, gamma: float = GAMMA):
    """Sum of gamma^t * reward over decisions [start, start + horizon), per episode.
    Rewards after a fall are already zero (the segment masks them)."""
    r = rewards[:, start:start + horizon]
    return (r * gamma ** np.arange(r.shape[1])).sum(axis=1)


def conditional_shapley(X: np.ndarray, f: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
    """Observational (conditional) Shapley values of f over discrete features X (n, d).

    v_x(S) = E[f(Z) | Z_S = x_S] under the empirical distribution of X weighted by w, so f is
    only evaluated on states that actually occurred: an unvisited state's Q is its zero
    initialization, not a learned value, and the interventional variant would mix those in.
    Exact over all 2^d coalitions. Returns phi (n, d) and the base value E[f]; each row of
    phi sums to f(x) - E[f]."""
    import pandas as pd
    from itertools import product
    from math import factorial

    n, d = X.shape
    cols = [f"x{i}" for i in range(d)]
    df = pd.DataFrame(X, columns=cols)
    df["wf"] = w * f
    df["w"] = w
    base = float((w * f).sum() / w.sum())
    values = {}
    for mask in product((0, 1), repeat=d):
        used = [c for c, m in zip(cols, mask) if m]
        if not used:
            values[mask] = np.full(n, base)
        else:
            g = df.groupby(used)[["wf", "w"]].transform("sum")
            values[mask] = (g["wf"] / g["w"]).to_numpy()
    phi = np.zeros((n, d))
    for mask, v in values.items():
        size = sum(mask)
        for i in range(d):
            if mask[i]:
                continue
            with_i = list(mask)
            with_i[i] = 1
            weight = factorial(size) * factorial(d - size - 1) / factorial(d)
            phi[:, i] += weight * (values[tuple(with_i)] - v)
    return phi, base
