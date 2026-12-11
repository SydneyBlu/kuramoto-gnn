"""Draw the coupling-recovery figure (coupling_recovery.png) of the blog post.

It plots stored results of the held-out trajectory prediction study on the
comparison branch (job Q, KuramotoConv at e0cd40a4e), without rerunning it:
for the `global` task, the coupling strength K estimated from noisy phase
observations by the gradient fit through KuramotoConv and by a least-squares
regression of finite-difference velocities, for each noise level. The
trajectories come from SciPy's DOP853 solver, not from KuramotoConv. Each
noise level has 15 fits per method (Erdős–Rényi, stochastic block model and
KarateClub graphs, seeds 0-4); the true value is K* = 0.5.

Usage (from blog/validation, with numpy and matplotlib):
    git show kuramoto-gnn-comparison:benchmark/kuramoto_gnn/results/sherlock_Q/results/heldout2/trajectory_prediction.json.gz > /tmp/trajectory_prediction.json.gz
    python make_coupling_recovery.py /tmp/trajectory_prediction.json.gz
Writes ../coupling_recovery.png and prints the numbers quoted in the post.
"""
import gzip
import json
import os
import sys

import numpy as np

import viz_style as vs

OUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir,
    "coupling_recovery.png")

METHODS = (  # key, label, color, marker, horizontal offset of the fit dots
    ("gradient", "Gradient fit through KuramotoConv", vs.PALETTE[0], "o",
     -0.0045),
    ("regression", "Least-squares regression", vs.PALETTE[1], "^", 0.0045),
)


def load(path):
    data = json.load(gzip.open(path))
    k_true = data["config"]["k_true"]
    noise = sorted(data["config"]["noise"])
    fits = {key: {s: [] for s in noise} for key, *_ in METHODS}
    for rec in data["records"]:
        if rec["task"] != "global":
            continue
        for key, *_ in METHODS:
            fits[key][rec["noise"]].append(rec["methods"][key]["k_hat"])
    return k_true, noise, fits


def main(path):
    k_true, noise, fits = load(path)
    for s in noise:
        g, r = (np.array(fits[key][s]) for key, *_ in METHODS)
        assert len(g) == len(r) == 15, (s, len(g), len(r))
        print(f"sigma={s}: K gradient {g.mean():.3f} (error "
              f"{100 * np.mean(abs(g - k_true) / k_true):.2f}%), regression "
              f"{r.mean():.3f} (error {100 * np.mean(abs(r - k_true) / k_true):.2f}%)")

    plt = vs.setup()
    fig, ax = plt.subplots(figsize=(vs.FIG_WIDTH_IN, 3.4))
    ax.axhline(k_true, color=vs.TEXT_SECONDARY, linewidth=1.0,
               linestyle="--", zorder=1)
    ax.text(noise[0] - 0.006, k_true + 0.004, f"True K = {k_true}",
            color=vs.TEXT_SECONDARY, fontsize=vs.FONT_SIZE_ANNOTATION,
            va="bottom", ha="left")
    for key, label, color, marker, dx in METHODS:
        means = [np.mean(fits[key][s]) for s in noise]
        for s in noise:
            ax.scatter(np.full(15, s + dx), fits[key][s], s=14, color=color,
                       alpha=0.35, linewidths=0, zorder=2)
        ax.plot(noise, means, color=color, marker=marker, markersize=8.5,
                linewidth=2.0, label=label, zorder=3)
        ax.annotate(label, (noise[-1], means[-1]), xytext=(15, 0),
                    textcoords="offset points", va="center", ha="left",
                    color=vs.TEXT, fontsize=vs.FONT_SIZE_ANNOTATION)
    ax.set_xticks(noise)
    ax.set_xticklabels([f"{s:g}" for s in noise])
    ax.set_xlim(noise[0] - 0.012, noise[-1] + 0.012)
    ax.set_xlabel("Noise added to the observed phases (standard deviation, rad)")
    ax.set_ylabel("Estimated coupling strength K")
    ax.legend(loc="lower left", handlelength=2.2)
    vs.set_panel_title(ax, "Recovering the coupling strength from noisy data")
    fig.subplots_adjust(left=0.1, right=0.68, top=0.88, bottom=0.16)
    fig.savefig(OUT_PATH, dpi=vs.FIG_DPI)
    print("Wrote", os.path.normpath(OUT_PATH))


if __name__ == "__main__":
    main(sys.argv[1])
