"""Tabular Q-learning baseline: steers the hand-tuned CPG gait using IMU feedback.

Every 0.5 s (25 control steps), the agent observes binned IMU tilt and rotation speed
plus the current gait settings, and picks one of 7 discrete adjustments (keep, faster,
slower, longer/shorter stroke, lean forward/back). Many copies run in parallel on MJX
and share one Q-table. Scored on the same fixed metrics as cpg.py via evaluate.py, and
compared with an "always keep" policy (the plain CPG gait) on the same episodes.

    python q_learning.py           # full run
    python q_learning.py --quick   # short smoke test
    python q_learning.py --decisions 3000   # longer training
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from cpg import PATTERNS, RESULTS, policy_at
from evaluate import report, summarize
from hand_env import CONTROL_DT, EPISODE_STEPS, METRICS, HandEnv

DECISION_STEPS = 25  # 0.5 s per Q-learning decision (40 decisions per 20 s episode)
N_DECISIONS = EPISODE_STEPS // DECISION_STEPS
N_ENVS = 256  # parallel environments during training
TRAIN_DECISIONS = 1000  # per env: 500 s = 25 episodes; 6.4M control steps in total
EVAL_EPISODES = 32
CALIB_EPISODES = 32

ALPHA = 0.1
GAMMA = 0.9  # per 0.5 s decision: looks about 5 s ahead
EPS_START = 0.50
EPS_END = 0.05

# Gait levels the agent moves between. Frequency covers a wide range in 0.25 Hz steps so the
# agent isn't boxed in around the base gait (a first version had only 1.5/2.0/2.5 Hz and lost
# to a fixed 2.25 Hz gait). Stroke and bias are one step either side of the base gait.
FREQS = jnp.array([1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0])
STROKE_STEP = 0.05
BIAS_STEP = 0.1
N_LEVELS = jnp.array([len(FREQS), 3, 3])  # (freq, stroke, bias)

# 7 discrete actions: [d_freq, d_stroke, d_bias] in grid steps.
ACTION_DELTAS = jnp.array([
    [0, 0, 0],    # 0: keep
    [1, 0, 0],    # 1: faster
    [-1, 0, 0],   # 2: slower
    [0, 1, 0],    # 3: longer stroke
    [0, -1, 0],   # 4: shorter stroke
    [0, 0, 1],    # 5: curl bias toward 0 (less forward lean)
    [0, 0, -1],   # 6: curl bias more negative (more forward lean)
], dtype=jnp.int32)
ACTION_NAMES = ["keep", "faster", "slower", "longer", "shorter", "bias+", "bias-"]
N_ACTIONS = ACTION_DELTAS.shape[0]
# 3 bins each for gravity x, gravity y and gyro norm, then the gait levels.
RADICES = (3, 3, 3, len(FREQS), 3, 3)
N_STATES = int(np.prod(RADICES))  # 1,701


def load_base_gait() -> dict:
    return json.loads((RESULTS / "cpg.json").read_text())["best"]["gait"]


def base_params(g: dict) -> dict:
    """The parts of the gait the agent doesn't change."""
    return {"phase": jnp.array(PATTERNS[g["pattern"]]), "duty": jnp.asarray(float(g["duty"])),
            "side": jnp.asarray(float(g["side"][0])),
            "side_lag": jnp.asarray(float(g["side"][1]))}


def make_levels(g: dict) -> dict:
    """Stroke and bias levels around the base gait, and the base gait's level indices."""
    freq_idx = int(np.argmin(np.abs(np.asarray(FREQS) - g["freq"])))
    assert abs(float(FREQS[freq_idx]) - g["freq"]) < 1e-6, f"base freq {g['freq']} not a level"
    offsets = jnp.array([-1.0, 0.0, 1.0])
    return {"strokes": g["stroke"] + STROKE_STEP * offsets,
            "biases": g["bias"] + BIAS_STEP * offsets,
            "init": jnp.array([freq_idx, 1, 1], dtype=jnp.int32)}


def gait_params(base: dict, levels: dict, gait_idx: jax.Array) -> dict:
    return {**base, "freq": FREQS[gait_idx[0]], "stroke": levels["strokes"][gait_idx[1]],
            "bias": levels["biases"][gait_idx[2]]}


def imu_features(obs: jax.Array) -> jax.Array:
    """Gravity x, gravity y (tilt, in the IMU frame) and gyro norm (rotation speed)."""
    return jnp.stack([obs[0], obs[1], jnp.linalg.norm(obs[3:6])])


def discretize(obs: jax.Array, gait_idx: jax.Array, bins: jax.Array) -> jax.Array:
    """Map IMU features (3 bins each, cut points bins[i]) + gait indices to a state index."""
    feats = imu_features(obs)
    dims = [jnp.digitize(feats[i], bins[i]) for i in range(3)] + [gait_idx[i] for i in range(3)]
    idx = jnp.zeros((), dtype=jnp.int32)
    for d, radix in zip(dims, RADICES):
        idx = idx * radix + d
    return idx


def apply_action(gait_idx: jax.Array, action: jax.Array) -> jax.Array:
    return jnp.clip(gait_idx + ACTION_DELTAS[action], 0, N_LEVELS - 1)


def make_segment(env: HandEnv, base: dict, levels: dict):
    """Run one decision (DECISION_STEPS control steps) of the CPG at fixed gait settings.

    `cycles` is the gait's running phase. It advances by freq * dt each step, so changing
    freq changes the speed of the cycle without making the fingers jump."""

    def segment(st, cycles, gait_idx, alive, sums):
        p = gait_params(base, levels, gait_idx)

        def body(c, _):
            st, cycles, alive, sums, rew, fell = c
            st = env.step(st, policy_at(p, cycles))
            cycles = jnp.mod(cycles + p["freq"] * CONTROL_DT, 1.0)
            m = {**st.metrics, "steps": jnp.ones(())}
            sums = {k: sums[k] + alive * m[k] for k in sums}
            rew = rew + alive * st.reward
            fell = fell | ((alive > 0) & (st.metrics["fell"] > 0.5))
            alive = alive * ~st.done
            return (st, cycles, alive, sums, rew, fell), None

        init = (st, cycles, alive, sums, jnp.zeros(()), jnp.zeros((), bool))
        (st, cycles, alive, sums, rew, fell), _ = jax.lax.scan(body, init, None,
                                                               length=DECISION_STEPS)
        return st, cycles, alive, sums, rew, fell

    return segment


def zero_sums() -> dict:
    return {k: jnp.zeros(()) for k in (*METRICS, "steps")}


def make_rollout(env: HandEnv, base: dict, levels: dict):
    """Greedy Q-policy on full episodes. Returns metric sums, action counts and the IMU
    features seen at each decision. A zero Q-table always picks action 0 (keep), which is
    the plain CPG gait."""
    segment = make_segment(env, base, levels)

    def one(q_table, bins, key):
        def decide(c, _):
            st, cycles, gait_idx, alive, sums, counts = c
            feats = imu_features(st.obs)
            act = jnp.argmax(q_table[discretize(st.obs, gait_idx, bins)])
            counts = counts.at[act].add(alive)
            gait_idx = apply_action(gait_idx, act)
            st, cycles, alive, sums, _, _ = segment(st, cycles, gait_idx, alive, sums)
            return (st, cycles, gait_idx, alive, sums, counts), (feats, alive)

        init = (env.reset(key), jnp.zeros(()), levels["init"], jnp.ones(()), zero_sums(),
                jnp.zeros(N_ACTIONS))
        (_, _, _, _, sums, counts), (feats, alive) = jax.lax.scan(decide, init, None,
                                                                   length=N_DECISIONS)
        return sums, counts, feats, alive

    return jax.jit(jax.vmap(one, in_axes=(None, None, 0)))


def calibrate_bins(rollout, key: jax.Array) -> jax.Array:
    """Cut points at the 33rd and 67th percentiles of each IMU feature while the gait is
    being tweaked at random, like early training, so each bin is visited about equally often.
    (The plain gait alone is so steady that its percentiles sit within 0.01 of each other.)"""
    k_q, k_ep = jax.random.split(key)
    random_q = jax.random.normal(k_q, (N_STATES, N_ACTIONS))
    start_bins = jnp.array([[0.24, 0.31], [-0.13, -0.06], [0.6, 1.1]])  # around the plain gait
    _, _, feats, alive = rollout(random_q, start_bins, jax.random.split(k_ep, CALIB_EPISODES))
    feats = np.asarray(feats).reshape(-1, 3)[np.asarray(alive).reshape(-1) > 0]
    return jnp.asarray(np.percentile(feats, [100 / 3, 200 / 3], axis=0).T)


def train(env: HandEnv, base: dict, levels: dict, bins: jax.Array, key: jax.Array,
          n_decisions: int):
    segment = jax.vmap(make_segment(env, base, levels))
    v_reset = jax.vmap(env.reset)
    v_discretize = jax.vmap(discretize, in_axes=(0, 0, None))
    v_apply = jax.vmap(apply_action)

    def train_step(carry, t):
        q_table, st, cycles, gait_idx, key = carry
        key, k_eps, k_act, k_rst = jax.random.split(key, 4)

        s = v_discretize(st.obs, gait_idx, bins)
        eps = EPS_START + (EPS_END - EPS_START) * t / max(n_decisions - 1, 1)
        greedy = jnp.argmax(q_table[s], axis=-1)
        rand_act = jax.random.randint(k_act, (N_ENVS,), 0, N_ACTIONS)
        actions = jnp.where(jax.random.uniform(k_eps, (N_ENVS,)) < eps, rand_act, greedy)

        gait_idx = v_apply(gait_idx, actions)
        sums = jax.tree.map(lambda x: jnp.zeros((N_ENVS,)), zero_sums())
        st, cycles, alive, _, rewards, fells = segment(st, cycles, gait_idx,
                                                        jnp.ones(N_ENVS), sums)
        s_next = v_discretize(st.obs, gait_idx, bins)

        # A fall ends the return; a timeout doesn't (the gait could have kept walking).
        targets = rewards + GAMMA * jnp.max(q_table[s_next], axis=-1) * ~fells
        td = targets - q_table[s, actions]
        # Average the updates of envs that hit the same (state, action) in this batch.
        counts = jnp.zeros_like(q_table).at[s, actions].add(1.0)
        td_sum = jnp.zeros_like(q_table).at[s, actions].add(td)
        q_table = q_table + ALPHA * td_sum / jnp.maximum(counts, 1.0)

        # Reset finished envs (fall or timeout) to a fresh episode and the base gait.
        done = alive == 0
        fresh = v_reset(jax.random.split(k_rst, N_ENVS))
        st = jax.tree.map(lambda r, c: jnp.where(done.reshape((-1,) + (1,) * (r.ndim - 1)), r, c),
                          fresh, st)
        cycles = jnp.where(done, 0.0, cycles)
        gait_idx = jnp.where(done[:, None], levels["init"], gait_idx)
        return (q_table, st, cycles, gait_idx, key), (rewards.mean(), fells.mean())

    @jax.jit
    def run_train(key):
        key, k_init = jax.random.split(key)
        init = (jnp.zeros((N_STATES, N_ACTIONS)), v_reset(jax.random.split(k_init, N_ENVS)),
                jnp.zeros(N_ENVS), jnp.tile(levels["init"], (N_ENVS, 1)), key)
        (q_table, *_), curve = jax.lax.scan(train_step, init, jnp.arange(n_decisions))
        return q_table, curve

    return run_train(key)


def score(rollout, q_table, bins, key):
    sums, counts, _, _ = rollout(q_table, bins, jax.random.split(key, EVAL_EPISODES))
    return summarize(jax.tree.map(np.asarray, sums)), np.asarray(counts).sum(axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short smoke test, nothing saved")
    ap.add_argument("--decisions", type=int, default=TRAIN_DECISIONS,
                    help="training decisions per env (each is 0.5 s)")
    args = ap.parse_args()
    n_decisions = 20 if args.quick else args.decisions

    env = HandEnv()
    gait = load_base_gait()
    base = base_params(gait)
    levels = make_levels(gait)
    rollout = make_rollout(env, base, levels)
    print(f"base gait: {gait}")
    print(f"levels: freq {np.asarray(FREQS).tolist()} Hz, "
          f"stroke {np.round(np.asarray(levels['strokes']), 3).tolist()}, "
          f"bias {np.round(np.asarray(levels['biases']), 3).tolist()}")

    start = time.time()
    bins = calibrate_bins(rollout, jax.random.PRNGKey(1))
    print(f"bins (gravity x, gravity y, gyro norm): {np.round(np.asarray(bins), 3).tolist()} "
          f"({time.time() - start:.0f} s)")

    print(f"training: {N_ENVS} envs x {n_decisions} decisions "
          f"({N_STATES} states x {N_ACTIONS} actions)")
    start = time.time()
    q_table, (curve_rew, curve_fell) = train(env, base, levels, bins, jax.random.PRNGKey(0),
                                             n_decisions)
    q_table.block_until_ready()
    train_s = time.time() - start
    steps = N_ENVS * n_decisions * DECISION_STEPS
    print(f"  {train_s:.0f} s, {steps / train_s:,.0f} steps/s; last 10% of training: "
          f"reward/decision {float(curve_rew[-max(n_decisions // 10, 1):].mean()):.2f}, "
          f"fall rate {float(curve_fell[-max(n_decisions // 10, 1):].mean()):.1%}")

    key = jax.random.PRNGKey(42)  # same episodes for both policies
    keep, _ = score(rollout, jnp.zeros_like(q_table), bins, key)
    learned, counts = score(rollout, q_table, bins, key)
    print(report("cpg (always keep)", keep))
    print(report("q_learning", learned))
    print("  actions: " + ", ".join(f"{n} {c / counts.sum():.0%}"
                                    for n, c in zip(ACTION_NAMES, counts)))
    visited = int((np.asarray(q_table) != 0).any(axis=1).sum())
    print(f"  states visited: {visited} of {N_STATES}")

    if args.quick:
        return
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "q_learning.json"
    mean = lambda s: {k: float(v.mean()) for k, v in s.items()}
    std = lambda s: {k: float(v.std()) for k, v in s.items()}
    out.write_text(json.dumps({
        "base_gait": gait,
        "levels": {"freq": np.asarray(FREQS).tolist(),
                   "stroke": np.asarray(levels["strokes"]).tolist(),
                   "bias": np.asarray(levels["biases"]).tolist()},
        "settings": {"decision_steps": DECISION_STEPS, "n_envs": N_ENVS,
                     "train_decisions": n_decisions, "alpha": ALPHA, "gamma": GAMMA,
                     "eps": [EPS_START, EPS_END]},
        "bins": np.asarray(bins).tolist(),
        "train_seconds": round(train_s, 1),
        "keep": {"mean": mean(keep), "std": std(keep)},
        "q_learning": {"mean": mean(learned), "std": std(learned)},
        "action_share": dict(zip(ACTION_NAMES, (counts / counts.sum()).tolist())),
        "states_visited": visited,
        "curve": {"reward_per_decision": np.asarray(curve_rew).tolist(),
                  "fall_rate": np.asarray(curve_fell).tolist()},
    }, indent=1))
    np.save(RESULTS / "q_table.npy", np.asarray(q_table))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
