"""Report figures from results/*.json, saved to results/figures/.

    python figures.py

1. distance.png: distance walked in 20 s per method (same 32 scoring episodes). ARS is the
   mean over training seeds, with each seed as a dot.
2. training.png: eval speed during training, ARS seeds against PPO runs. Speed (m/s), not
   distance, because ARS evaluates on 10 s episodes and PPO on 20 s ones.
3. servo_commands.png: one servo's command over 2 s, hand-tuned CPG against ARS (seed 0).
4. fingertip_lift.png: fingertip lift against curl angle per finger, hand pinned in the air,
   with the ±0.5 rad action range shaded.
"""

import json

import jax.numpy as jnp
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from cpg import RESULTS, policy
from hand_env import ACTION_SCALE, CONTROL_DT, EPISODE_STEPS
from scene import HAND_JOINT, HOME_KEY, MJX_WORLD_PATH

FIGURES = RESULTS / "figures"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
AQUA, YELLOW = "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ARS_SEEDS = ["ars_noclock"] + [f"ars_seed{s}" for s in range(1, 10)]  # seed 0 is ars_noclock
PPO_RUNS = {"ppo": "PPO run 1", "ppo_lownoise": "PPO run 2", "ppo_bigbatch": "PPO run 3"}


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.xaxis.label.set_color(TEXT2)
    ax.yaxis.label.set_color(TEXT2)


def distance_figure(ars_runs):
    seeds = np.array([r["scores"]["mean"]["distance"] for r in ars_runs])
    q = load("q_learning")
    rows = [  # label, distance, seed dots
        ("Hand-tuned CPG", load("cpg")["best"]["distance"], None),
        ("Q-learning on the CPG", q["q_learning"]["mean"]["distance"], None),
        (f"ARS, linear policy\n(mean of {len(seeds)} seeds)", seeds.mean(), seeds),
        ("ARS, gentle reward", load("ars_gentle")["scores"]["mean"]["distance"], None),
        ("PPO, best of runs 1–3", max(load(n)["scores"]["mean"]["distance"] for n in PPO_RUNS),
         None),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    y = np.arange(len(rows))[::-1]
    for yi, (label, d, dots) in zip(y, rows):
        color = ORANGE if label.startswith("PPO") else BLUE
        ax.barh(yi, d, height=0.55, color=color)
        if dots is not None:
            ax.errorbar(d, yi, xerr=dots.std(), color=TEXT, capsize=3, lw=1)
            ax.scatter(dots, np.full_like(dots, yi), s=14, color="white", edgecolor=TEXT,
                       lw=0.8, zorder=3)
            text_x = max(d + dots.std(), dots.max())
        else:
            text_x = max(d, 0)
        ax.text(text_x + 0.04, yi, f"{d:.2f} m", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9, color=TEXT)
    ax.set_xlabel("distance walked in 20 s (m), 32 episodes")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.25 + 0.3)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_title("Distance walked by each method", loc="left", fontsize=11, color=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "distance.png")


def training_figure(ars_runs):
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    for i, r in enumerate(ars_runs):
        sec = r["settings"]["episode"] * CONTROL_DT
        steps = [c["step"] / 1e6 for c in r["curve"]]
        ax.plot(steps, [c["distance"] / sec for c in r["curve"]], color=BLUE, lw=1.5,
                alpha=0.8, label=f"ARS ({len(ars_runs)} seeds)" if i == 0 else None)
    for i, name in enumerate(PPO_RUNS):
        r = load(name)
        steps = [c["step"] / 1e6 for c in r["curve"]]
        ax.plot(steps, [c["distance"] / (EPISODE_STEPS * CONTROL_DT) for c in r["curve"]],
                color=ORANGE, lw=1.5, alpha=0.8, label="PPO (runs 1–3)" if i == 0 else None)
    cpg = load("cpg")["best"]["speed"]
    ax.axhline(cpg, color=GRAY, lw=1, ls="--")
    ax.text(20.5, cpg, "hand-tuned CPG", va="bottom", ha="right", fontsize=8, color=TEXT2)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel("eval speed (m/s)")
    ax.set_title("Walking speed during training", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.6)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "training.png")


def servo_figure():
    from view_ars import rollout
    from view_cpg import load_best_params

    servo, start, seconds = 0, 5.0, 2.0  # finger 1 (index), motor 1; skip the first 5 s
    steps = np.arange(int(start / CONTROL_DT), int((start + seconds) / CONTROL_DT))
    gait = load_best_params()
    cpg = np.array([float(policy(gait, None, jnp.asarray(k))[servo]) for k in steps])
    _, acts = rollout("ars_noclock")
    ars = acts[steps, servo]
    t = steps * CONTROL_DT - start
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=200)
    ax.plot(t, ACTION_SCALE * cpg, color=GRAY, lw=2)
    ax.plot(t, ACTION_SCALE * ars, color=BLUE, lw=2)
    ax.text(t[-1] + 0.03, ACTION_SCALE * cpg[-1], "hand-tuned CPG\n(2.25 Hz)", va="center",
            fontsize=8, color=TEXT2)
    ax.text(t[-1] + 0.03, ACTION_SCALE * ars[-1], "ARS\n(~6.3 Hz)", va="center", fontsize=8,
            color=TEXT)
    ax.set_xlim(0, seconds + 0.45)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("servo command (rad from standing)")
    ax.set_title("Index finger servo command over 2 s", loc="left", fontsize=11, color=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "servo_commands.png")


def tip_offsets(curls):
    """Fingertip offset (mm) from home for each finger and curl, hand pinned in the air,
    floor contacts off, 1 s to settle. Curl turns a finger's two servos opposite ways."""
    m = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH))
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    d = mujoco.MjData(m)
    key = m.key(HOME_KEY).id
    ja, va = m.jnt_qposadr[m.joint(HAND_JOINT).id], m.jnt_dofadr[m.joint(HAND_JOINT).id]
    sites = ["fingertip_index", "fingertip_middle", "fingertip_ring", "fingertip_thumb"]

    def settle(finger, a):
        mujoco.mj_resetDataKeyframe(m, d, key)
        root = d.qpos[ja:ja + 7].copy()
        root[2] += 0.2
        c = d.ctrl.copy()
        c[2 * finger] += a
        c[2 * finger + 1] -= a
        d.ctrl[:] = np.clip(c, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        for _ in range(int(1 / m.opt.timestep)):
            d.qpos[ja:ja + 7], d.qvel[va:va + 6] = root, 0
            mujoco.mj_step(m, d)
        return d.site(sites[finger]).xpos.copy()

    out = np.zeros((4, len(curls), 3))
    for f in range(4):
        home = settle(f, 0.0)
        out[f] = [(settle(f, a) - home) * 1000 for a in curls]
    return out


def lift_figure():
    curls = np.linspace(-1.0, 1.0, 21)
    lift = tip_offsets(curls)[:, :, 2]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    ax.axvspan(-0.5, 0.5, color="#f2f2f2", lw=0)
    ax.text(0, 66, "training range (±0.5 rad)", ha="center", fontsize=8, color=TEXT2)
    names, colors = ["index", "middle", "ring", "thumb"], [BLUE, ORANGE, AQUA, YELLOW]
    for f in range(4):
        ax.plot(curls, lift[f], color=colors[f], lw=2, label=names[f],
                ls="--" if names[f] == "ring" else "-")  # ring lies on top of index
        ax.scatter(curls[0], lift[f, 0], s=18, color=colors[f], zorder=3)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-10, 72)
    ax.set_xlabel("finger curl (rad from standing)")
    ax.set_ylabel("fingertip lift (mm)")
    ax.set_title("How high each fingertip lifts", loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "fingertip_lift.png")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    ars_runs = [r for r in map(load, ARS_SEEDS) if r is not None]
    distance_figure(ars_runs)
    training_figure(ars_runs)
    servo_figure()
    lift_figure()
    print(f"saved 4 figures to {FIGURES} ({len(ars_runs)} ARS seeds)")


if __name__ == "__main__":
    main()
