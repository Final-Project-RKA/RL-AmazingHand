"""Report figures from results/*.json, saved to results/figures/.

    python figures.py

1. distance.png: distance walked in 20 s per method (same 32 scoring episodes). ARS is the
   mean over training seeds, with each seed as a dot.
2. training.png: eval speed during training, ARS seeds against PPO runs. Speed (m/s), not
   distance, because ARS evaluates on 10 s episodes and PPO on 20 s ones.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from cpg import RESULTS
from hand_env import CONTROL_DT, EPISODE_STEPS

FIGURES = RESULTS / "figures"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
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


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    ars_runs = [r for r in map(load, ARS_SEEDS) if r is not None]
    distance_figure(ars_runs)
    training_figure(ars_runs)
    print(f"saved {FIGURES}/distance.png and training.png ({len(ars_runs)} ARS seeds)")


if __name__ == "__main__":
    main()
