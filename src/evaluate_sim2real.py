"""Score trained policies in two fixed conditions for the sim-to-real ablation: "ideal" (no
delay, speed limit, backlash or randomization) and "proxy", the real hand as measured
(0.343 kg, 8-15 deg backlash, 40 ms delay, 0.18 rad/step speed limit, kp 3.0).

Each run is rebuilt from its results file: its clock, action scale and policy, with the
reward settings irrelevant and the training randomization replaced by the condition's.
Besides evaluate.summarize's scores it records, while the hand is up, each fingertip's
gap to the floor (95th percentile, mm), the commanded servo range (deg, mean over the 8
servos) and the strongest frequency of the commands (Hz).

    python evaluate_sim2real.py cpg ars_gentle A1 A2 B1   # writes results/sim2real.json
"""

import argparse
import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from brax_env import env_kwargs
from cpg import RESULTS, policy as cpg_policy, to_params
from evaluate import summarize
from hand_env import CONTROL_DT, EPISODE_STEPS, METRICS, TIP_RADIUS, HandEnv

EPISODES = 32
EVAL_KEY = 42
CONDITIONS = {
    "ideal": {},
    "proxy": {"mass": (0.343, 0.343), "backlash": (0.14, 0.26), "delay": (2, 2),
              "slew": (0.18, 0.18), "kp": (3.0, 3.0)},
}
# HandEnv v3 (2026-12-14): the proxy as the real hand starts and senses it (10 steps standing at
# home first, a table slicker than the model's 1.2, the joint angle read at the servo shaft
# before the slack, joint speeds from the change in that reading), and a harder one at the worst measured end of every factor: top of the
# slack range, 60 ms delay, the slowest servo (5.3 rad/s), a weaker supply and a slick table.
PROXY_V3 = {**CONDITIONS["proxy"], "settle_steps": 10, "friction": (0.7, 0.7),
            "sensor_shaft": True, "vel_from_angle": True}
CONDITIONS["proxy_v3"] = PROXY_V3
CONDITIONS["proxy_hard"] = {**PROXY_V3, "backlash": (0.26, 0.31), "delay": (3, 3),
                            "slew": (0.11, 0.11), "kp": (2.5, 2.5), "force": (0.7, 0.7),
                            "friction": (0.5, 0.5)}
FINGERS = ("index", "middle", "ring", "thumb")


def load(name: str):
    """(settings, policy(params, obs, step), params batched over EPISODES) for a results
    file: cpg.json's best gait, an ARS run (_params.npz) or a PPO run (_params.pkl)."""
    if name == "cpg":
        gait = json.loads((RESULTS / "cpg.json").read_text())["best"]["gait"]
        gait["side"] = tuple(gait["side"])
        return {}, cpg_policy, to_params([gait] * EPISODES)
    settings = json.loads((RESULTS / f"{name}.json").read_text())["settings"]
    rep = lambda tree: jax.tree.map(lambda x: jnp.repeat(jnp.asarray(x)[None], EPISODES, 0), tree)
    table = RESULTS / f"{name}_table.npy"
    if table.exists():  # open-loop gait (ppo_analysis.save_gait_table): one command per clock step
        return settings, lambda t, obs, step: t[step % t.shape[0]], rep(np.load(table))
    npz = RESULTS / f"{name}_params.npz"
    if npz.exists():
        p = np.load(npz)

        def ars_policy(params, obs, step):
            del step
            w, mean, std = params
            return jnp.clip(((obs - mean) / std) @ w, -1.0, 1.0)

        return settings, ars_policy, rep((p["weights"], p["mean"], p["std"]))
    params = model.load_params(str(RESULTS / f"{name}_params.pkl"))
    env = HandEnv(**ideal_kwargs(settings))
    nets = ppo_networks.make_ppo_networks(
        env.obs_size, env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(settings.get("policy_layers", [128] * 4)))
    make_policy = ppo_networks.make_inference_fn(nets)

    def ppo_policy(p, obs, step):  # params as an argument: one compile serves every PPO run
        del step
        return make_policy(p, deterministic=True)(obs, jax.random.PRNGKey(0))[0]

    return settings, ppo_policy, rep(params)


def ideal_kwargs(settings: dict) -> dict:
    """What the policy needs from the env (clock, action scale, which joint angle it reads),
    nothing else."""
    kw = env_kwargs(settings)
    return {"clock_hz": kw["clock_hz"], "action_scale": kw["action_scale"],
            "sensor_shaft": kw["sensor_shaft"], "vel_from_angle": kw["vel_from_angle"],
            "cpg_prior": kw["cpg_prior"]}


def kind(name: str, settings: dict):
    """Which policy function load() returns: runs of one kind share a compiled rollout."""
    if name == "cpg":
        return "cpg"
    if (RESULTS / f"{name}_table.npy").exists():
        return "table"
    if (RESULTS / f"{name}_params.npz").exists():
        return "ars"
    return "ppo", tuple(settings.get("policy_layers", [128] * 4))


_ROLLOUTS = {}  # (policy kind, env settings) -> jitted rollout, reused by every run of that kind


def evaluate(name: str, condition: dict, episodes: int = EPISODES, dr: dict | None = None) -> dict:
    """Per-episode scores and per-step records of one run in one condition.

    dr: per-episode values that replace the episode's randomization draws (e.g. {"backlash":
    (episodes, 8) array}), so one batch can sweep a factor. Episodes past EPISODES reuse the
    same EPISODES keys (and params) in turn, so every swept value sees the same episodes."""
    settings, policy, params = load(name)
    kw = {**ideal_kwargs(settings), **condition}
    env = HandEnv(**kw)
    idx = np.arange(episodes) % EPISODES
    params = jax.tree.map(lambda x: x[idx], params)

    def one(p, key, over):
        def body(carry, _):
            st, alive = carry
            action = policy(p, st.obs, st.step)
            st = env.step(st, action)
            clear = st.data.site_xpos[env.tip_sites][:, 2] - TIP_RADIUS
            rec = {**st.metrics, "alive": alive, "clear": clear,
                   "cmd": env.action_scale * jnp.clip(action, -1, 1)}
            return (st, alive * ~st.done), rec

        st = env.reset(key)
        if over is not None:
            st = dataclasses.replace(st, dr={**st.dr, **over})
        _, rec = jax.lax.scan(body, (st, jnp.ones(())), None, length=EPISODE_STEPS)
        return rec

    rollout = _ROLLOUTS.setdefault((kind(name, settings), repr(sorted(kw.items())), dr and tuple(sorted(dr))),
                                   jax.jit(jax.vmap(one)))
    keys = jax.random.split(jax.random.PRNGKey(EVAL_KEY), EPISODES)[idx]
    over = None if dr is None else {k: jnp.asarray(v) for k, v in dr.items()}
    rec = jax.tree.map(np.asarray, rollout(params, keys, over))
    alive = rec["alive"]
    sums = {k: (rec[k] * alive).sum(1) for k in METRICS}
    sums["steps"] = alive.sum(1)
    scores = summarize(sums)
    clear_p95, cmd_ptp, freq = [], [], []
    for e in range(episodes):
        up = alive[e] > 0
        clear_p95.append(np.percentile(rec["clear"][e][up], 95, axis=0) * 1000)
        cmd = rec["cmd"][e][up]
        cmd_ptp.append(np.degrees(np.ptp(cmd, axis=0)).mean())
        spec = np.abs(np.fft.rfft(cmd - cmd.mean(0), axis=0)).mean(1)
        freq.append(np.fft.rfftfreq(len(cmd), CONTROL_DT)[1:][np.argmax(spec[1:])])
    clear_p95 = np.array(clear_p95)
    scores.update({f"clear_p95_{f}": clear_p95[:, i] for i, f in enumerate(FINGERS)})
    scores.update(cmd_ptp=np.array(cmd_ptp), freq=np.array(freq))
    return {"scores": scores, "records": rec}


def summary(scores: dict) -> dict:
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in scores.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", help="cpg or results file names, e.g. ars_gentle A1")
    ap.add_argument("--out", default="sim2real.json")
    args = ap.parse_args()
    out = RESULTS / args.out
    table = json.loads(out.read_text()) if out.exists() else {}
    for name in args.names:
        table[name] = {}
        for cond, kw in CONDITIONS.items():
            s = evaluate(name, kw)["scores"]
            table[name][cond] = summary(s)
            print(f"{name:12s} {cond:10s}: {s['distance'].mean():.3f} ± {s['distance'].std():.3f} m, "
                  f"fell {s['fell'].mean():.0%}, load {s['load'].mean():.2f}, "
                  f"clear p95 {[round(float(s[f'clear_p95_{f}'].mean()), 1) for f in FINGERS]} mm, "
                  f"cmd ptp {s['cmd_ptp'].mean():.1f} deg, {np.median(s['freq']):.2f} Hz",
                  flush=True)
        out.write_text(json.dumps(table, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
