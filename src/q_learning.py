"""Tabular Q-learning baseline: steers the hand-tuned CPG gait using IMU feedback.

Every 0.5 s (25 control steps), the agent observes binned IMU tilt and angular speed
plus the current gait settings, and picks one of 7 discrete adjustments (keep, faster,
slower, longer/shorter stroke, lean forward/back). Many copies run in parallel on MJX
and share one Q-table. Scored on the same fixed metrics as cpg.py via evaluate.py.

    python q_learning.py
"""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from cpg import PATTERNS, RESULTS, policy as cpg_policy
from evaluate import report, summarize
from hand_env import CONTROL_DT, EPISODE_STEPS, METRICS, HandEnv

DECISION_STEPS = 25  # 0.5 s per Q-learning decision (40 decisions per 20 s episode)
N_ENVS = 256  # parallel environments during training
TRAIN_MACRO_STEPS = 200  # 100 s per env -> 1,280,000 control steps total
EVAL_EPISODES = 32

ALPHA = 0.1
GAMMA = 0.99
EPS_START = 0.50
EPS_END = 0.05

# Discrete gait levels centered on the best 20 s CPG gait (2.0 Hz, 0.15 rad, -0.10 bias).
FREQS = jnp.array([1.5, 2.0, 2.5])
STROKES = jnp.array([0.10, 0.15, 0.20])
BIASES = jnp.array([-0.20, -0.10, 0.00])
INIT_GAIT_IDX = jnp.array([1, 1, 1], dtype=jnp.int32)  # (freq_idx, stroke_idx, bias_idx)

# 7 discrete actions: [d_freq, d_stroke, d_bias].
ACTION_DELTAS = jnp.array([
    [0, 0, 0],    # 0: keep
    [1, 0, 0],    # 1: faster
    [-1, 0, 0],   # 2: slower
    [0, 1, 0],    # 3: longer stroke
    [0, -1, 0],   # 4: shorter stroke
    [0, 0, 1],    # 5: curl bias forward
    [0, 0, -1],   # 6: curl bias back
], dtype=jnp.int32)
N_ACTIONS = ACTION_DELTAS.shape[0]

# State bins centered around the home pose IMU reading (gravity ~ [0.34, -0.10, -0.93]).
G0_BINS = jnp.array([0.24, 0.44])
G1_BINS = jnp.array([-0.20, 0.00])
GYRO_BINS = jnp.array([0.30, 1.00])
N_STATES = 3 * 3 * 3 * 3 * 3 * 3  # 729


def load_base_gait() -> dict:
    data = json.loads((RESULTS / "cpg.json").read_text())
    return data["best"]["gait"]


def discretize(obs: jax.Array, gait_idx: jax.Array) -> jax.Array:
    """Map continuous IMU observation + current gait indices to a flat state in [0, 729)."""
    g0 = jnp.digitize(obs[0], G0_BINS)
    g1 = jnp.digitize(obs[1], G1_BINS)
    gyro = jnp.digitize(jnp.linalg.norm(obs[3:6]), GYRO_BINS)
    dims = (g0, g1, gyro, gait_idx[0], gait_idx[1], gait_idx[2])
    idx = jnp.zeros((), dtype=jnp.int32)
    for d in dims:
        idx = idx * 3 + d
    return idx


def gait_params(base_phase: jax.Array, base_duty: float, base_side: float,
                base_lag: float, gait_idx: jax.Array) -> dict:
    return {
        "phase": base_phase,
        "freq": FREQS[gait_idx[0]],
        "stroke": STROKES[gait_idx[1]],
        "duty": jnp.asarray(base_duty),
        "side": jnp.asarray(base_side),
        "side_lag": jnp.asarray(base_lag),
        "bias": BIASES[gait_idx[2]],
    }


def apply_action(gait_idx: jax.Array, action: jax.Array) -> jax.Array:
    return jnp.clip(gait_idx + ACTION_DELTAS[action], 0, 2)


def make_macro_step(env: HandEnv, base_gait: dict):
    """Run DECISION_STEPS (0.5 s) of CPG control for one env, returning updated state + reward."""
    base_phase = jnp.array(PATTERNS[base_gait["pattern"]])
    base_duty = float(base_gait["duty"])
    base_side = float(base_gait["side"][0])
    base_lag = float(base_gait["side"][1])

    def macro_step(env_state, gait_idx):
        p = gait_params(base_phase, base_duty, base_side, base_lag, gait_idx)

        def body(carry, _):
            st, rew, alive, fell = carry
            act = cpg_policy(p, st.obs, st.step)
            st = env.step(st, act)
            rew = rew + alive * st.reward
            fell = fell | (alive & (st.metrics["fell"] > 0.5))
            alive = alive & ~st.done
            return (st, rew, alive, fell), None

        (env_state, total_rew, alive, fell), _ = jax.lax.scan(
            body,
            (env_state, jnp.zeros(()), jnp.ones((), dtype=bool), jnp.zeros((), dtype=bool)),
            None,
            length=DECISION_STEPS,
        )
        return env_state, total_rew, ~alive, fell

    return macro_step


def train(env: HandEnv, base_gait: dict, key: jax.Array) -> jax.Array:
    macro_step = jax.vmap(make_macro_step(env, base_gait))
    v_reset = jax.vmap(env.reset)
    v_discretize = jax.vmap(discretize)
    v_apply = jax.vmap(apply_action)

    def train_step(carry, t):
        q_table, env_states, gait_idxs, key = carry
        key, k_eps, k_act, k_rst = jax.random.split(key, 4)

        states_idx = v_discretize(env_states.obs, gait_idxs)
        eps = EPS_START + (EPS_END - EPS_START) * (t / (TRAIN_MACRO_STEPS - 1))

        greedy = jnp.argmax(q_table[states_idx], axis=-1)
        rand_act = jax.random.randint(k_act, (N_ENVS,), 0, N_ACTIONS)
        explore = jax.random.uniform(k_eps, (N_ENVS,)) < eps
        actions = jnp.where(explore, rand_act, greedy)

        next_gait_idxs = v_apply(gait_idxs, actions)
        next_env_states, rewards, dones, fells = macro_step(env_states, next_gait_idxs)
        next_states_idx = v_discretize(next_env_states.obs, next_gait_idxs)

        best_next = jnp.max(q_table[next_states_idx], axis=-1)
        targets = rewards + GAMMA * best_next * (~fells)
        td_errors = targets - q_table[states_idx, actions]

        # Average updates per (state, action) visited in this parallel batch.
        counts = jnp.zeros_like(q_table).at[states_idx, actions].add(1.0)
        delta_sum = jnp.zeros_like(q_table).at[states_idx, actions].add(td_errors)
        q_table = q_table + ALPHA * jnp.where(counts > 0, delta_sum / jnp.maximum(counts, 1.0), 0.0)

        # Auto-reset finished environments and their gait settings.
        rst_states = v_reset(jax.random.split(k_rst, N_ENVS))
        env_states = jax.tree.map(
            lambda r, c: jnp.where(dones.reshape((-1,) + (1,) * (r.ndim - 1)), r, c),
            rst_states,
            next_env_states,
        )
        gait_idxs = jnp.where(dones[:, None], INIT_GAIT_IDX[None, :], next_gait_idxs)
        return (q_table, env_states, gait_idxs, key), (rewards.mean(), fells.mean())

    @jax.jit
    def run_train(key):
        key, k_init = jax.random.split(key)
        env_states = v_reset(jax.random.split(k_init, N_ENVS))
        gait_idxs = jnp.tile(INIT_GAIT_IDX, (N_ENVS, 1))
        q_table = jnp.zeros((N_STATES, N_ACTIONS))
        (q_table, _, _, _), (mean_rews, mean_fells) = jax.lax.scan(
            train_step, (q_table, env_states, gait_idxs, key), jnp.arange(TRAIN_MACRO_STEPS)
        )
        return q_table, mean_rews, mean_fells

    return run_train(key)


def evaluate(env: HandEnv, base_gait: dict, q_table: jax.Array, key: jax.Array):
    """Score the greedy Q-policy on EVAL_EPISODES full 20 s episodes using METRICS."""
    base_phase = jnp.array(PATTERNS[base_gait["pattern"]])
    base_duty = float(base_gait["duty"])
    base_side = float(base_gait["side"][0])
    base_lag = float(base_gait["side"][1])
    n_decisions = EPISODE_STEPS // DECISION_STEPS

    def eval_one(ep_key):
        def decision_body(carry, _):
            st, gait_idx, sums, alive, act_counts = carry
            s_idx = discretize(st.obs, gait_idx)
            act = jnp.argmax(q_table[s_idx])
            act_counts = act_counts.at[act].add(alive.astype(jnp.int32))
            gait_idx = apply_action(gait_idx, act)
            p = gait_params(base_phase, base_duty, base_side, base_lag, gait_idx)

            def step_body(inner, _):
                st, sums, alive = inner
                st = env.step(st, cpg_policy(p, st.obs, st.step))
                step_metrics = {**st.metrics, "steps": jnp.ones(())}
                sums = {k: sums[k] + alive * step_metrics[k] for k in sums}
                return (st, sums, alive * ~st.done), None

            (st, sums, alive), _ = jax.lax.scan(step_body, (st, sums, alive), None,
                                                 length=DECISION_STEPS)
            return (st, gait_idx, sums, alive, act_counts), None

        sums = {k: jnp.zeros(()) for k in (*METRICS, "steps")}
        act_counts = jnp.zeros((N_ACTIONS,), dtype=jnp.int32)
        (_, _, sums, _, act_counts), _ = jax.lax.scan(
            decision_body,
            (env.reset(ep_key), INIT_GAIT_IDX, sums, jnp.ones(()), act_counts),
            None,
            length=n_decisions,
        )
        return sums, act_counts

    sums, act_counts = jax.jit(jax.vmap(eval_one))(jax.random.split(key, EVAL_EPISODES))
    scores = summarize(jax.tree.map(np.asarray, sums))
    return scores, np.asarray(act_counts).sum(axis=0)


def main() -> None:
    env = HandEnv()
    base_gait = load_base_gait()
    print(f"base gait: {base_gait}")
    print(f"training tabular Q-learning: {N_ENVS} envs x {TRAIN_MACRO_STEPS} macro-steps "
          f"({N_STATES} states x {N_ACTIONS} actions)...")

    start = time.time()
    q_table, mean_rews, mean_fells = train(env, base_gait, jax.random.PRNGKey(0))
    q_table.block_until_ready()
    train_s = time.time() - start
    print(f"  trained in {train_s:.1f} s; final macro-reward {float(mean_rews[-10:].mean()):.2f}, "
          f"fall rate {float(mean_fells[-10:].mean()):.1%}")

    scores, act_counts = evaluate(env, base_gait, q_table, jax.random.PRNGKey(42))
    print(report("q_learning", scores))
    print(f"  action counts (keep, +f, -f, +s, -s, +b, -b): {act_counts.tolist()}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "q_learning.json"
    out.write_text(json.dumps({
        "base_gait": base_gait,
        "train_seconds": round(train_s, 1),
        "scores": {k: float(v.mean()) for k, v in scores.items()},
        "scores_std": {k: float(v.std()) for k, v in scores.items()},
        "action_counts": act_counts.tolist(),
    }, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
