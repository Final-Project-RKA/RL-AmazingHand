"""Seluruh gambar data untuk naskah, hitam putih, dari results/ dan report/data/.

    uv run python report/gambar.py            # semua
    uv run python report/gambar.py jarak xai  # sebagian
"""
import csv, json, os, pathlib, sys
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, HERE = ROOT / "results", pathlib.Path(__file__).parent
DATA, FIG = HERE / "data", HERE / "figures"
W = 6.5  # inci, lebar teks naskah
K, G1, G2, G3, G4 = "0.0", "0.35", "0.6", "0.8", "0.92"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.8, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "lines.linewidth": 1.2, "hatch.linewidth": 0.5, "pdf.fonttype": 42, "savefig.dpi": 400,
    "axes.prop_cycle": matplotlib.cycler(color=["0.0"]), "image.cmap": "gray"})
koma = lambda nd: FuncFormatter(lambda v, _: f"{v:.{nd}f}".replace(".", ",").replace("-", "\u2212"))
num = lambda v, nd=2: f"{v:.{nd}f}".replace(".", ",").replace("-", "\u2212")
J = lambda p: json.loads((RES / p).read_text())
C = lambda p: list(csv.DictReader(open(RES / p)))


def judul(ax, huruf, teks):
    ax.set_title(f"({huruf}) {teks}", loc="left", pad=5)


def simpan(fig, nama):
    fig.savefig(FIG / f"{nama}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("tersimpan", nama, flush=True)


def jarak():
    seeds = np.array([J(f"{n}.json")["scores"]["mean"]["distance"]
                      for n in ["ars_noclock"] + [f"ars_seed{i}" for i in range(1, 5)]])
    g = J("ars_gentle.json")["scores"]
    rows = [("PPO tahap 1 (terbaik dari 3)", max(J(f"{n}.json")["scores"]["mean"]["distance"]
                                            for n in ("ppo", "ppo_lownoise", "ppo_bigbatch")), 0, G3, "xxx"),
            ("CPG hasil tuning", .828, .011, "1.0", "..."),
            ("ARS linear (5 seed)", seeds.mean(), seeds.std(), G3, ""),
            ("ARS gentle", g["mean"]["distance"], .035, G2, ""),
            ("PPO v2 (checkpoint terbaik)", 3.265, .012, G1, "")]
    fig, ax = plt.subplots(figsize=(W, 1.85))
    for i, (n, d, s, c, h) in enumerate(rows[::-1]):
        ax.barh(i, d, .62, color=c, edgecolor=K, lw=.6, hatch=h)
        if s: ax.errorbar(d, i, xerr=s, color=K, capsize=2.5, lw=.8)
        x = d + s
        if "5 seed" in n:
            ax.plot(seeds, np.full(5, i), "o", ms=3.4, mfc="w", mec=K, mew=.7, zorder=4); x = seeds.max()
        ax.text(x + .05, i, f"{num(d)} m", va="center")
    ax.set_yticks(range(5), [r[0] for r in rows[::-1]]); ax.invert_yaxis()
    ax.set_xlim(0, 3.7); ax.set_xlabel("Jarak tempuh dalam 20 s (m), 32 episode, kondisi ideal")
    ax.xaxis.set_major_formatter(koma(1))
    simpan(fig, "jarak")


def latih():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"wspace": .27})
    ax = axs[0]
    for i, n in enumerate(["ars_noclock"] + [f"ars_seed{i}" for i in range(1, 5)]):
        r = J(f"{n}.json"); sec = r["settings"]["episode"] * .02
        ax.plot([c["step"] / 1e6 for c in r["curve"]], [100 * c["distance"] / sec for c in r["curve"]],
                color=K, lw=1, label="ARS (5 seed)" if not i else None)
    for (n, l), ls in zip({"ppo": "PPO ke-1", "ppo_lownoise": "PPO ke-2", "ppo_bigbatch": "PPO ke-3"}.items(),
                          [":", "--", "-."]):
        r = J(f"{n}.json")
        ax.plot([c["step"] / 1e6 for c in r["curve"]], [100 * c["distance"] / 20 for c in r["curve"]],
                color=G1, lw=1.1, ls=ls, label=l)
    v = [c for c in J("ppo_v2.json")["curve"] if c["step"] < 21e6]
    ax.plot([c["step"] / 1e6 for c in v], [5 * c["distance"] for c in v], color=G2, lw=1.6, label="PPO v2")
    ax.axhline(4.14, color=G2, lw=.8); ax.text(20.5, 4.35, "CPG", ha="right", color=G1)
    ax.axhline(0, color=G3, lw=.6); ax.set_yticks([0, 4, 8, 12, 16]); ax.set_ylim(-2, 27)
    ax.set_xlabel("Training step (juta)"); ax.set_ylabel("Kecepatan evaluasi (cm/s)")
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.02, 1.02)); judul(ax, "a", "ARS dan PPO pada 20 juta step pertama")
    ax = axs[1]; c = J("ppo_v2.json")["curve"]; s = np.array([e["step"] / 1e6 for e in c])
    ax.plot(s, [e["distance"] for e in c], color=K, label="Jarak (m)")
    b = int(np.argmax([e["distance"] for e in c]))
    ax.plot(s[b], c[b]["distance"], "o", mfc="w", mec=K, ms=5)
    ax.annotate("policy disimpan\n(30,2 juta step)", (s[b], c[b]["distance"]), (42, .55), va="center",
                arrowprops={"arrowstyle": "-", "lw": .6})
    ax.set_xlabel("Training step (juta)"); ax.set_ylabel("Jarak evaluasi (m)"); ax.set_ylim(-.2, 3.6)
    ax.yaxis.set_major_formatter(koma(1))
    a2 = ax.twinx(); a2.plot(s, [e["reward"] for e in c], color=G2, lw=1, ls="--"); a2.spines["right"].set_visible(True)
    a2.set_ylabel("Reward episode (garis putus)"); a2.set_ylim(-316, 5700)
    judul(ax, "b", "PPO v2, 130 juta step")
    simpan(fig, "latih")


def angkat():
    from figures import tip_offsets
    cu = np.linspace(-1, 1, 21); z = tip_offsets(cu)[:, :, 2]
    np.save(DATA / "angkat.npy", z)
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    ax.axvspan(-.5, .5, color=G4, lw=0); ax.text(0, 64, "action range ±0,5 rad", ha="center", color=G1)
    for f, (n, ls, m, c) in enumerate([("telunjuk", "-", "o", K), ("tengah", "-", "s", G1), ("manis", "--", "^", K), ("ibu jari", ":", "D", K)]):
        ax.plot(cu, z[f], color=c, ls=ls, marker=m, ms=3.4, mfc="w", mew=.7, markevery=2, label=n, lw=1)
    ax.axhline(0, color=G2, lw=.6); ax.set_xlabel("Lengkungan jari dari pose berdiri (rad)")
    ax.set_ylabel("Kenaikan ujung jari (mm)"); ax.legend(); ax.set_xticks([-1, -.5, 0, .5, 1]); ax.set_ylim(-9, 70); ax.xaxis.set_major_formatter(koma(1))
    simpan(fig, "angkat"); print(dict(zip(cu.round(1), z.T.round(1).tolist())))


def perintah():
    z = np.load(DATA / "jejak.npz"); t0, n = 250, 100; t = np.arange(n) * .02
    fig, axs = plt.subplots(3, 2, figsize=(W, 3.25), sharex="col", gridspec_kw={"wspace": .22, "hspace": .62})
    for i, (k, l, f0) in enumerate([("cpg_ideal", "CPG", 2.25), ("ars_ideal", "ARS gentle", 6.35), ("ppo2_ideal", "PPO v2", 4.55)]):
        c = np.degrees(z[f"{k}/cmd"])
        u, v = np.argsort(-np.ptp(c[t0:t0 + n], axis=0))[:2]; ax = axs[i, 0]; ax.plot(t, c[t0:t0 + n, u], color=K, label="rentang terbesar"); ax.plot(t, c[t0:t0 + n, v], color=G2, ls="--", label="terbesar kedua")
        ax.set_ylabel("Perintah (°)"); ax.set_ylim(-31, 31); judul(ax, "ace"[i], l)
        if not i: ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.03, .95), handlelength=1.3, columnspacing=.9, handletextpad=.4)
        ax = axs[i, 1]; s = np.abs(np.fft.rfft(c - c.mean(0), axis=0)) * 2 / len(c); s = s.mean(1); f = np.fft.rfftfreq(len(c), .02)
        ax.fill_between(f, s, color=G3, lw=0); ax.plot(f, s, color=K, lw=.8); p = f[1:][np.argmax(s[1:])]
        ax.text(p + .4, s.max() * .9, f"{num(p)} Hz"); ax.set_ylabel("Amplitudo (°)"); ax.set_xlim(0, 25); ax.set_ylim(0, None); ax.set_yticks([0, 5, 10] if not i else [0, 2, 4])
        judul(ax, "bdf"[i], f"Spektrum {l}")
    axs[2, 0].set_xlabel("Waktu (s)"); axs[2, 0].xaxis.set_major_formatter(koma(1)); axs[2, 1].set_xlabel("Frekuensi (Hz)"); fig.align_ylabels()
    simpan(fig, "perintah")


def celah():
    """Poros servo dan sendi jari pada backlash 12 derajat: gerak kecil habis di dalam backlash."""
    t = np.arange(0, 2, .02); b = 12
    def rantai(a, f):
        s = a * np.sin(2 * np.pi * f * t); q = np.zeros_like(s); last = 0.
        for i, x in enumerate(s): last = np.clip(last, x - b / 2, x + b / 2); q[i] = last
        return s, q
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.98), gridspec_kw={"wspace": .42, "width_ratios": [1, 1, .95]})
    for ax, a, h in zip(axs, (5.5, 14), "ab"):
        s, q = rantai(a, 2); ax.plot(t, s, color=G2, ls="--", label="poros servo"); ax.plot(t, q, color=K, label="sendi jari")
        ax.set_ylim(-19, 19); ax.set_xlabel("Waktu (s)"); judul(ax, h, f"Rentang {num(2*a,0)}°, backlash 12°"); ax.set_xlim(0, 1.5)
        ax.xaxis.set_major_formatter(koma(1))
    axs[0].set_ylabel("Sudut (°)"); axs[0].legend(loc="upper center", ncol=2, columnspacing=.7, handlelength=1.3, handletextpad=.4, fontsize=7.2, bbox_to_anchor=(.52, 1.03))
    ax = axs[2]; r = np.linspace(0, 45, 200)
    for bb, ls in ((0, ":"), (6, "-."), (12, "-"), (18, "--")): ax.plot(r, np.maximum(r - bb, 0), color=K, ls=ls, lw=1, label=f"{bb}°")
    ax.set_xlabel("Command range $R$ (°)"); ax.set_ylabel("Rentang sendi (°)"); ax.legend(title="backlash $b$", title_fontsize=7.8, handlelength=2); judul(ax, "c", "Effective range $e=R-b$")
    simpan(fig, "celah")


def ablasi():
    T = C("ablation_sim2real/main_table.csv"); m = J("ablation_sim2real/metrics.json")
    ids = ["M0-CPG", "M0-ARS", "A1", "A2", "B1", "C1", "C2", "D1"]; lab = ["CPG", "ARS\ngentle", "A1", "A2", "B1", "C1", "C2", "D1"]
    g = {(r["id"], r["kondisi"]): r for r in T}
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"wspace": .25, "width_ratios": [1.45, 1]})
    ax = axs[0]; x = np.arange(8)
    for o, c, col, h in ((-.2, "ideal", G4, ""), (.2, "proxy", G1, "")):
        d = np.array([float(g[i, c]["jarak [m]"]) for i in ids]); s = np.array([float(g[i, c]["std [m]"]) for i in ids])
        ax.bar(x + o, d, .38, yerr=s, color=col, edgecolor=K, lw=.6, error_kw={"lw": .7, "capsize": 1.8}, label={"ideal": "ideal", "proxy": "proxy"}[c], hatch=h)
        for xi, i, di, si in zip(x, ids, d, s):
            f = float(g[i, c]["jatuh %"])
            if f > 50: ax.text(xi + o, di - si - .05, f"jatuh\n{f:.0f}%", ha="center", va="top", fontsize=6.8, linespacing=.9)
    ax.axhline(0, color=K, lw=.6); ax.set_xticks(x, lab, linespacing=.85); ax.set_ylim(-.5, 2.4); ax.set_ylabel("Jarak 20 s (m)"); ax.legend(); ax.yaxis.set_major_formatter(koma(1)); judul(ax, "a", "Ideal terhadap proxy")
    ax = axs[1]
    for n, l, ls, mk, cc in (("M0-ARS", "ARS gentle", "-", "o", K), ("C2", "C2", "--", "s", K), ("B1", "B1", ":", "^", G1), ("D1", "D1", "-.", "D", G1)):
        b = m["backlash_sweep"][n]; ax.plot([int(k) for k in b], list(b.values()), color=cc, ls=ls, marker=mk, mfc="w", ms=4, label=l)
    ppo = [(0, 3.266), (4, 2.544), (8, 1.154), (12, .005), (15, .002), (18, 0)]
    ax.plot(*zip(*ppo), color=G2, marker="v", mfc="w", ms=4, label="PPO v2")
    ax.set_xlabel("Backlash sambungan (°)"); ax.set_ylabel("Jarak 20 s (m)"); ax.legend(); ax.yaxis.set_major_formatter(koma(1)); judul(ax, "b", "Sweep backlash saja")
    simpan(fig, "ablasi")


def kurva_v3():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.4), gridspec_kw={"wspace": .42, "width_ratios": [1, 1, .95]})
    ax = axs[0]
    for n, l, ls, c in (("ars_v3_s0", "from scratch", ":", K), ("ars_v3_prior_s0", "gait prior, drag penalty", "--", G1), ("ars_v3_robust_s0", "gait prior, reward akhir", "-", K), ("ars_v3_robust_s1", None, "-", G2)):
        r = J(f"{n}.json")["curve"]; ax.plot([e["step"] / 1e6 for e in r], [10 * e["distance"] for e in r], ls=ls, color=c, label=l)
    ax.set_xlabel("Training step (juta)"); ax.set_ylabel("Kecepatan evaluasi (cm/s)"); judul(ax, "a", "ARS"); ax.set_ylim(-.5, 11.5)
    ax.legend(loc="upper left", handlelength=1.8)
    ax = axs[1]
    for n, l, ls, c in (("v3_scratch2_s0", "from scratch", ":", K), ("v3_prior2_s0", "gait prior", "--", G1), ("v3_speed_robust", "speed-robust", "-", K), ("v3_robust_s0", "robust (3 seed)", "-", G2), ("v3_robust_s1", None, "-", G2), ("v3_robust_s2", None, "-", G2)):
        r = J(f"ppo_v3/{n}.json")["curve"]; ax.plot([e["step"] / 1e6 for e in r], [5 * e["distance"] for e in r], ls=ls, color=c, label=l)
    ax.set_xlabel("Training step (juta)"); judul(ax, "b", "PPO"); ax.set_ylim(-.5, 11.5); ax.legend(loc="upper left", handlelength=1.8)
    ax = axs[2]  # jebakan imbalan ARS, episode 500 langkah
    ax.bar([0, 1], [476, 412], .6, color=[G4, G1], edgecolor=K, lw=.6)
    for i, v in enumerate((476, 412)): ax.text(i, v + 8, str(v), ha="center")
    ax.set_xticks([0, 1], ["diam\nberdiri", "gait\nprior"]); ax.set_ylim(0, 560); ax.set_ylabel("Reward per episode"); judul(ax, "c", "Reward trap")
    simpan(fig, "kurva_v3")


V3 = [("prior_w0", "Gait prior saja", "1.0", "..."), ("ars_v3_robust_s0", "ARS residual, seed 0", G3, ""), ("ars_v3_robust_s1", "ARS residual, seed 1", G3, "///"),
      ("ppo_v3/v3_robust_s2_best", "PPO robust, seed 2", G1, ""), ("ppo_v3/v3_speed_robust_best", "PPO speed-robust", K, "")]


def v3():
    R = json.loads((DATA / "eval_tambahan.json").read_text())["kondisi"]
    for k, d in json.loads((DATA / "eval_kritik.json").read_text())["banyak"].items():  # 256 episode
        n, c = k.split("|"); R.setdefault(n, {})[c] = d
    fig, ax = plt.subplots(figsize=(W, 2.6)); cs = ["ideal", "proxy", "proxy_v3", "proxy_hard"]; rng = np.random.default_rng(0)
    for j, (n, l, c, h) in enumerate(V3):
        for i, k in enumerate(cs):
            d = np.array(R[n][k]["distance"]); x = i + (j - 2) * .165
            b = np.array([rng.choice(d, len(d)).mean() for _ in range(4000)]); lo, hi = np.percentile(b, [2.5, 97.5])
            ax.bar(x, d.mean(), .155, color=c, edgecolor=K, lw=.6, hatch=h, label=l if not i else None)
            ax.errorbar(x, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], color=K if j < 3 else G2, capsize=1.8, lw=.8)
            f = 100 * np.mean(R[n][k]["fell"])
            if f >= 1: ax.text(x, max(hi, 0) + .04 if d.mean() > 0 else lo - (.13 if j == 4 else .04), f"{f:.0f}%", ha="center", va="bottom" if d.mean() > 0 else "top", fontsize=6.6)
    ax.axhline(0, color=K, lw=.6); ax.set_xticks(range(4), ["ideal", "proxy", "proxy v3", "proxy hard"]); ax.set_ylabel("Jarak 20 s (m)")
    ax.set_ylim(-.42, 1.85); ax.set_yticks([0, .5, 1, 1.5]); ax.yaxis.set_major_formatter(koma(1)); ax.legend(loc="upper left", ncol=1, bbox_to_anchor=(0, 1.04)); simpan(fig, "v3")


def sel_aturan():
    """Sel uji aturan: (seed, skala, backlash, jarak, jatuh, command range), rata-rata 32 episode."""
    D = json.loads((DATA / "eval_kritik.json").read_text())["aturan"]; out = []
    for k, d in D.items():
        p, s = k.split("|"); z = {n: np.reshape(d[n], (5, 32)).mean(1) for n in ("distance", "fell", "cmd_ptp")}
        out += [(int(p[-6]), float(s), b, z["distance"][i], z["fell"][i], z["cmd_ptp"][i]) for i, b in enumerate((6, 9, 12, 15, 18))]
    return np.array(out)


def aturan():
    a = sel_aturan(); fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"wspace": .25}); ax = axs[0]; e = a[:, 5] - a[:, 2]
    for s, f, m in ((0, K, "o"), (1, "w", "s")):
        q = a[:, 0] == s; ax.plot(e[q], a[q, 3], m, ms=4, mfc=f, mec=K, mew=.7, label=f"PPO robust, seed {s}")
    x = np.linspace(2.6, 18, 10); ax.plot(x, .126 * x - .332, color=G1, ls="--", lw=1, label="garis dari PPO speed-robust")
    ax.axvspan(18, 32, color=G4, lw=0, zorder=0); ax.set_xlim(0, 32); ax.set_ylim(-.35, 3.7); ax.legend(loc="upper left", labelspacing=.25)
    ax.set_xlabel("Effective range $e=R-b$ (°)"); ax.set_ylabel("Jarak 20 s (m)"); judul(ax, "a", "Taksiran pada seed yang tidak dipakai")
    ax = axs[1]
    for s, m in ((0, "o"), (1, "s")):
        for pilih, ls, f, l in ((lambda b: .55, ":", "w", "skala tetap 0,55"), (lambda b: min((.45, .55, .65), key=lambda c: abs(c - (16 + b) / 51)), "-", K, "skala terdekat dengan $c^*$")):
            y = [a[(a[:, 0] == s) & (a[:, 2] == b) & np.isclose(a[:, 1], pilih(b)), 3][0] for b in (6, 9, 12, 15, 18)]
            ax.plot((6, 9, 12, 15, 18), y, color=K if f == K else G1, ls=ls, marker=m, mfc=f, ms=4, lw=1, label=f"{l}, seed {s}")
    ax.set_xticks((6, 9, 12, 15, 18)); ax.set_ylim(-.35, 3.7); ax.legend(loc="upper left", labelspacing=.25); ax.set_xlabel("Backlash $b$ (°)"); judul(ax, "b", "Skala tetap terhadap aturan")
    for x in axs: x.set_yticks([0, 1, 2]); x.axhline(0, color=G2, lw=.5)
    simpan(fig, "aturan")


def heading():
    D = json.loads((DATA / "eval_kritik.json").read_text()); U, B = D["ulang"], D["banyak"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"wspace": .25}); P = (("ars_v3_robust_s0", "ARS residual, seed 0", "o", "w"), ("ppo_v3/v3_speed_robust_best", "PPO speed-robust", "s", K))
    for n, l, m, f in P:
        axs[0].plot(U[f"{n}|proxy_v3|a"]["distance"], U[f"{n}|proxy_v3|b"]["distance"], m, ms=3.8, mfc=f, mec=K, mew=.7, label=l)
        axs[1].plot(np.abs(B[f"{n}|proxy_v3"]["yaw"]), B[f"{n}|proxy_v3"]["distance"], m, ms=2.8, mfc=f, mec=K, mew=.5, label=l)
    axs[0].plot([-1, 2.6], [-1, 2.6], color=G2, lw=.8, ls="--"); axs[0].set_xlabel("Jarak pada evaluasi pertama (m)"); axs[0].set_ylabel("Jarak pada evaluasi kedua (m)"); judul(axs[0], "a", "Evaluasi identik yang diulang")
    axs[1].set_xlabel("Perubahan heading mutlak dalam 20 s (°)"); axs[1].set_ylabel("Jarak maju 20 s (m)"); judul(axs[1], "b", "Jarak terhadap heading")
    axs[0].legend(loc="lower right", handletextpad=.2); axs[1].legend(loc="upper right", handletextpad=.2)
    for x in axs: x.set_yticks([-1, 0, 1, 2])
    axs[1].set_ylim(-1.15, 3.1)
    simpan(fig, "heading")


def efektif():
    S = C("ppo_v3/analysis/scale_slack_proxy_v3.csv"); SW = C("ppo_v3/analysis/slack_sweep_proxy_v3.csv")
    A = json.loads((DATA / "eval_tambahan.json").read_text())["sapuan"]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw={"wspace": .3})
    ax = axs[0]
    for n, l, ls, m in (("ppo_v3/v3_speed_robust_best", "PPO speed-robust", "-", "o"), ("ppo_v3/v3_robust_s2_best", "PPO robust, seed 2", "--", "s")):
        r = [x for x in SW if x["policy"] == n]; ax.plot([float(x["slack_deg"]) for x in r], [float(x["distance_m"]) for x in r], color=K, ls=ls, marker=m, mfc="w", ms=3.6, label=l, lw=1)
    for n, l, m, c in (("ars_v3_robust_s0", "ARS residual, seed 0", "^", G1), ("ars_v3_robust_s1", "ARS residual, seed 1", "v", G1), ("prior_w0", "Gait prior saja", "D", G2)):
        ax.plot(A[n]["slack_deg"], np.mean(A[n]["distance"], 1), color=c, marker=m, mfc="w", ms=3.6, label=l, lw=1, ls={"^": "-", "v": "--"}.get(m, ":"))
    ax.set_ylim(-.35, 3.75); ax.legend(loc="upper left", handlelength=2, labelspacing=.25); ax.set_xlabel("Backlash $b$ (°)"); ax.set_ylabel("Jarak 20 s (m)"); judul(ax, "a", "Skala tetap 0,55")
    mk = {"0.45": "o", "0.55": "s", "0.65": "^", "0.75": "D", "0.9": "v", "0.9000000000000001": "v"}
    sc = sorted({float(x["action_scale"]) for x in S}); ms = dict(zip(sc, "osv^DP*"))
    ax = axs[1]
    for s in sc:
        r = [x for x in S if float(x["action_scale"]) == s and x["policy"].endswith("speed_robust_best")]
        ax.plot([float(x["slack_deg"]) for x in r], [float(x["distance_m"]) for x in r], color=str(.75 * (s - sc[0]) / (sc[-1] - sc[0])), marker=ms[s], mfc="w", ms=3.6, lw=1, label=num(s))
    ax.set_ylim(-.35, 3.75); ax.legend(title="action scale (rad)", title_fontsize=7.8, ncol=3, loc="upper left", columnspacing=.8, handlelength=1.6); ax.set_xlabel("Backlash $b$ (°)"); judul(ax, "b", "Skala diubah")
    ax = axs[2]
    for n, f, l in (("speed_robust_best", K, "PPO speed-robust"), ("robust_s2_best", "w", "PPO robust, seed 2")):
        r = [x for x in S if x["policy"].endswith(n)]
        ax.plot([float(x["cmd_ptp_deg"]) - float(x["slack_deg"]) for x in r], [float(x["distance_m"]) for x in r], "o", ms=3.8, mfc=f, mec=K, mew=.7, label=l)
    e = np.linspace(2.6, 18, 10); ax.plot(e, .126 * e - .332, color=G1, ls="--", lw=1, label="garis untuk $e<18$°")
    ax.axvspan(18, 32, color=G4, lw=0, zorder=0); ax.set_xlim(0, 32); ax.set_ylim(-.35, 3.75); ax.legend(loc="upper left", labelspacing=.25)
    ax.set_xlabel("Effective range $e=R-b$ (°)"); judul(ax, "c", "Jarak terhadap effective range")
    for a in axs: a.set_yticks([0, 1, 2]); a.axhline(0, color=G2, lw=.5)
    simpan(fig, "efektif")


def xai():
    s = C("ppo_v3/analysis/xai_sensitivity.csv")[0]; p = [r for r in C("ppo_v3/analysis/xai_permutation.csv") if "cepat" in r["kebijakan"]]
    ks = ["clock", "last_action", "jpos", "jvel", "gyro", "acc", "gravity"]; nm = ["clock", "action terakhir", "sudut sendi", "kecepatan sendi", "giroskop", "akselerometer", "gravitasi"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"wspace": .12}, sharey=True); y = np.arange(7)
    v = [float(s[k]) for k in ks]; axs[0].barh(y, v, .62, color=G3, edgecolor=K, lw=.6)
    for i, a in zip(y, v): axs[0].text(a + 1, i, f"{num(a,1)}%", va="center")
    axs[0].set_yticks(y, nm); axs[0].invert_yaxis(); axs[0].set_xlim(0, 66); axs[0].set_xlabel("Bagian sensitivity output (%)"); judul(axs[0], "a", "Gradient sensitivity")
    d = {r["kelompok diacak"]: r for r in p}; m = np.array([float(d[k]["Δ jarak [m]"]) for k in ks]); lo = np.array([float(d[k]["CI95 bawah"]) for k in ks]); hi = np.array([float(d[k]["CI95 atas"]) for k in ks])
    sig = (lo > 0) | (hi < 0)
    axs[1].barh(y, m, .62, color=[G1 if q else "w" for q in sig], edgecolor=K, lw=.6, xerr=[m - lo, hi - m], error_kw={"lw": .8, "capsize": 2, "ecolor": K})
    axs[1].axvline(0, color=K, lw=.6); axs[1].set_xlabel("Perubahan jarak setelah diacak (m)"); axs[1].xaxis.set_major_formatter(koma(1)); judul(axs[1], "b", "Permutation importance")
    simpan(fig, "xai")


def qlearn():
    m = J("q_learning_xai/metrics.json"); z = np.load(RES / "q_learning_xai/train.npz")
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.8), gridspec_kw={"wspace": .55, "width_ratios": [1, 1, .9]})
    ax = axs[0]; w = 60; sm = lambda x: np.convolve(x, np.ones(w) / w, "valid")
    for i, (a, l, ls, c) in enumerate(((0, "dengan IMU", "-", K), (3, "tanpa IMU", "--", G1))):
        r = z["stat_distance"][a:a + 3].mean(0) * 100; ax.plot(np.arange(len(sm(r))) + w / 2, sm(r), color=c, ls=ls, label=l, lw=1)
    ax.set_xlabel("Keputusan ke-"); ax.set_ylabel("Jarak per keputusan (cm)");
    ax.legend(loc="lower right"); ax.yaxis.set_major_formatter(koma(1)); judul(ax, "a", "Pelatihan")
    ax = axs[1]; f, g = m["full_distance_per_seed"], m["gait_only_distance_per_seed"]
    ax.axhline(m["keep_distance"], color=G2, lw=.9, ls="--"); ax.text(2.45, m["keep_distance"] + .0015, "CPG tetap", ha="right", color=G1, va="bottom")
    ax.plot(range(3), f, "o", color=K, ms=5, label="dengan IMU"); ax.plot(range(3), g, "s", mfc="w", mec=K, ms=5, label="tanpa IMU")
    ax.set_xticks(range(3), ["seed 0", "seed 1", "seed 2"]); ax.set_xlim(-.4, 2.5); ax.set_ylim(.785, .85); ax.yaxis.set_major_formatter(koma(2)); ax.set_ylabel("Jarak 20 s (m)", labelpad=4); ax.legend(loc="lower left", handletextpad=.2); judul(ax, "b", "Hasil akhir")
    ax = axs[2]; s = m["shap_faster_slower"]; ks = sorted(s, key=s.get); nm = {"freq": "frekuensi", "gravity_x": "gravitasi x", "gravity_y": "gravitasi y", "gyro": "giroskop", "stroke": "langkah", "bias": "bias"}
    ax.barh(range(6), [s[k] for k in ks], .62, color=G3, edgecolor=K, lw=.6); ax.set_yticks(range(6), [nm[k] for k in ks]); ax.set_xlabel("Rata-rata |nilai Shapley|"); judul(ax, "c", "Atribusi state")
    simpan(fig, "qlearn")


def render(qpos, az=135., el=-20., dist=.42, wh=(900, 700), look=None, garis=None):
    import mujoco
    from scene import MJX_WORLD_PATH
    m = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH)); m.vis.global_.offwidth, m.vis.global_.offheight = wh
    m.vis.quality.offsamples = 8
    m.site_rgba[:, 3] = 0; lt = m.geom("lantai").id; m.mat_rgba[m.geom_matid[lt]] = [1, 1, 1, 1]; m.mat_reflectance[:] = 0; m.mat_texid[:] = -1; m.vis.headlight.ambient[:] = .45; m.vis.headlight.diffuse[:] = .45
    d = mujoco.MjData(m); r = mujoco.Renderer(m, height=wh[1], width=wh[0]); out = []
    for q in qpos:
        d.qpos[:] = q; mujoco.mj_forward(m, d); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        p = d.sensor("palm_pos").data; cam.lookat[:] = look if look is not None else [p[0], p[1], .06]; cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(d, camera=cam); im = r.render().astype(float) @ [.299, .587, .114]
        r.enable_segmentation_rendering(); r.update_scene(d, camera=cam); sg = r.render()[..., 0]; r.disable_segmentation_rendering()
        from scipy.ndimage import binary_dilation
        fl = sg == lt; bd = (sg >= 0) & ~fl
        im[fl] = np.clip(im[fl] * 255 / np.percentile(im[fl], 90), 0, 255)  # latar dan lantai putih, bayangan tetap
        im[fl] = 255 - (255 - im[fl]) * .45
        im[(sg < 0) | (fl & binary_dilation(sg < 0, iterations=4))] = 255
        im[fl & (im > 225)] = 255
        im[bd] = np.clip(im[bd] * .88 + 22, 0, 232)
        tepi = np.zeros_like(bd); tepi[:, 1:] |= sg[:, 1:] != sg[:, :-1]; tepi[1:] |= sg[1:] != sg[:-1]
        im[tepi & binary_dilation(bd, iterations=2)] *= .35  # garis tepi antarbagian
        # proyeksi titik dunia ke piksel
        f = .5 * wh[1] / np.tan(np.radians(m.vis.global_.fovy) / 2); a, e = np.radians(az), np.radians(el)
        fw = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]); rt = np.array([np.sin(a), -np.cos(a), 0]); up = np.cross(rt, fw); pos = np.array(cam.lookat) - dist * fw
        pr = lambda x: (lambda v: (wh[0] / 2 + f * (v @ rt) / (v @ fw), wh[1] / 2 - f * (v @ up) / (v @ fw)))(np.asarray(x) - pos)
        out.append((im, pr, {n: d.site(n).xpos.copy() for n in ("fingertip_index", "fingertip_middle", "fingertip_ring", "fingertip_thumb", "imu", "palm")}))
    return out


def tangan():
    import mujoco
    from scene import MJX_WORLD_PATH
    q = mujoco.MjModel.from_xml_path(str(MJX_WORLD_PATH)).key("home").qpos
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={"wspace": .05})
    wh = (1100, 900); gar = {"arrowstyle": "-", "lw": .6, "color": K}; pan = {"arrowstyle": "-|>", "lw": .9, "color": K, "mutation_scale": 8, "shrinkA": 0, "shrinkB": 0}
    kaki = (("fingertip_index", "telunjuk"), ("fingertip_middle", "tengah"), ("fingertip_ring", "manis"), ("fingertip_thumb", "ibu jari"))
    lab = [{"fingertip_index": (930, 640), "fingertip_middle": (880, 800), "fingertip_ring": (500, 850), "fingertip_thumb": (150, 690), "imu": (130, 250)},
           {"fingertip_middle": (900, 790), "fingertip_ring": (560, 800), "fingertip_thumb": (160, 760), "imu": (120, 200)}]
    for i, (ax, az, el, t) in enumerate(((axs[0], 125, -18, "Tampak serong"), (axs[1], 90, -4, "Tampak samping"))):
        im, pr, s = render([q], az, el, .36, wh)[0]
        ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.axis("off"); ax.set_title(f"({'ab'[i]}) {t}", loc="left"); ax.set_xlim(0, wh[0]); ax.set_ylim(wh[1], 0)
        for n, l in kaki + (("imu", "IMU GY-521"),):
            if n in lab[i]: ax.annotate(l, np.add(pr(s[n]), (46, -30) if n.endswith("index") else (0, 0)), lab[i][n], arrowprops=gar, ha="center", va="center", fontsize=8)
        p0 = s["palm"]; a = pr([p0[0] + .05, p0[1], .165]); b = pr([p0[0] + .12, p0[1], .165])
        ax.annotate("", b, a, arrowprops=pan); ax.text((a[0] + b[0]) / 2, min(a[1], b[1]) - 22, "arah jalan (+x)", ha="center", fontsize=8)
        if i:
            x = p0[0] - .105; u, v = pr([x, p0[1], 0]), pr([x, p0[1], p0[2]]); ax.annotate("", v, u, arrowprops={**pan, "arrowstyle": "<|-|>", "mutation_scale": 6}); ax.text(u[0] - 14, (u[1] + v[1]) / 2, "10,4 cm", ha="right", va="center", fontsize=8)
    simpan(fig, "tangan"); print({k: v.round(3).tolist() for k, v in s.items()})


def film():
    z = np.load(DATA / "jejak.npz"); fig, axs = plt.subplots(2, 6, figsize=(W, 2.5), gridspec_kw={"wspace": .02, "hspace": .12})
    for r, (k, l) in enumerate((("arsres_hard", "ARS residual"), ("ppo3_hard", "PPO"))):
        ids = 500 + np.arange(6) * 5; q = z[f"{k}/qpos"][ids]; x0 = z[f"{k}/palm"][500]  # satu siklus 2 Hz = 25 langkah
        for c, (i, (im, pr, _)) in enumerate(zip(ids, render(q, 90, -6, .30, (420, 420), look=[x0[0] + .02, x0[1], .055]))):
            ax = axs[r, c]; ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.axis("off")
            u = pr([x0[0], x0[1], 0])[0]; ax.plot([u, u], [40, 395], color=G1, lw=.6, ls=":")
            if not r: ax.set_title(f"{(i - 500) * 20} ms", pad=2)
        axs[r, 0].text(-.04, .5, l, rotation=90, va="center", ha="right", transform=axs[r, 0].transAxes)
    simpan(fig, "film")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    semua = dict(jarak=jarak, latih=latih, angkat=angkat, celah=celah, perintah=perintah, ablasi=ablasi, kurva_v3=kurva_v3, v3=v3, efektif=efektif, aturan=aturan, heading=heading, xai=xai, qlearn=qlearn, tangan=tangan, film=film)
    for n in sys.argv[1:] or semua: semua[n]()
