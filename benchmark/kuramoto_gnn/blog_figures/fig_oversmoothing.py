"""Draw blog Figure 6 (oversmoothing.png): accuracy and smoothness versus depth on Cora."""
import os
import csv
import json
import os.path as osp
import statistics

import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator

import viz_style as vs

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.dirname(HERE)  # benchmark/kuramoto_gnn
OUT_DIR = "."  # set from --out

RUN_FILES = [
    osp.join(BENCH_DIR, "results/sherlock_A/results/oversmoothing/kuramoto.json"),
    osp.join(BENCH_DIR, "results/sherlock_A/results/oversmoothing/kuramoto_omega0.json"),
    osp.join(BENCH_DIR, "results/sherlock_A/results/oversmoothing/gcn.json"),
    osp.join(BENCH_DIR, "results/sherlock_C/results/oversmoothing/diffusion.json"),
    osp.join(BENCH_DIR, "results/sherlock_J/results/oversmoothing_cora/baselines.json"),
]

MODEL_ORDER = [
    "kuramoto",
    "gcn",
    "kuramoto_omega0",
    "diffusion",
    "gcnii",
    "antisymmetric",
]

# Emphasis hierarchy: primary (2.2), controls (1.4), background others (1.2)
STYLE_OVERRIDES = {
    "kuramoto": (vs.SERIES["kuramoto"][0], "o", "-", 2.2, 6.2, 0.10),
    "gcn": (vs.SERIES["gcn"][0], "^", "-", 2.2, 6.2, 0.10),
    "kuramoto_omega0": (vs.SERIES["kuramoto_omega0"][0], "s", "--", 1.4, 5.2, 0.08),
    "diffusion": (vs.SERIES["diffusion"][0], "D", "-.", 1.4, 5.0, 0.08),
    "gcnii": ("#8a8a8a", "P", "-", 1.2, 4.8, 0.07),
    "antisymmetric": ("#b0b0b0", "v", "-", 1.2, 4.8, 0.07),
}

# Ticks, legend and direct labels: one step above the shared 9 pt so they stay
# legible at article width (about 680 px).
SMALL_TEXT = 10.0

METRICS = [
    ("test", "Test accuracy (%)", "  \u00b7  lines: mean of 3 seeds, bands: min\u2013max", 100.0),
    ("dirichlet", "Dirichlet energy", "  \u00b7  decoder input", 1.0),
    ("mad", "MAD", "  \u00b7  decoder input", 1.0),
]

LEGEND_SHORT = {
    "kuramoto": "KuramotoGNN",
    "kuramoto_omega0": "Zero-freq. (\u03a9 = 0)",
    "diffusion": "Diffusion (GRAND-l, \u03a9 = 0)",
    "gcn": "GCN",
    "gcnii": "GCNII",
    "antisymmetric": "A-DGN",
}


def load_summary():
    """Load and aggregate records identically to plot_results.py."""
    records = []
    for path in RUN_FILES:
        with open(path) as f:
            records += [r for r in json.load(f) if "error" not in r]

    datasets = sorted({r.get("dataset", "Cora") for r in records})
    if len(datasets) > 1:
        raise ValueError(f"Input files mix datasets: {', '.join(datasets)}")

    summary = {}
    for name in MODEL_ORDER:
        values = sorted({r["value"] for r in records if r["model"] == name})
        for value in values:
            runs = [
                r for r in records if r["model"] == name and r["value"] == value
            ]
            row = {}
            for key, _, _, scale in METRICS:
                xs = [scale * r[key] for r in runs]
                row[key] = (
                    statistics.mean(xs),
                    statistics.stdev(xs) if len(xs) > 1 else 0.0,
                )
                row[key, "range"] = (min(xs), max(xs))
            row["seeds"] = len(runs)
            row["sec"] = statistics.mean(r["time_per_epoch"] for r in runs)
            summary[name, value] = row
    return summary


def write_values_csv(summary, out_path):
    """Write all plotted values and ranges to CSV for verification."""
    fields = [
        "model", "T_or_L", "seeds",
        "test_mean_pct", "test_std_pct", "test_min_pct", "test_max_pct",
        "dirichlet_mean", "dirichlet_std", "dirichlet_min", "dirichlet_max",
        "mad_mean", "mad_std", "mad_min", "mad_max",
        "s_per_epoch",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (name, value), row in summary.items():
            writer.writerow({
                "model": name,
                "T_or_L": value,
                "seeds": row["seeds"],
                "test_mean_pct": f"{row['test'][0]:.6f}",
                "test_std_pct": f"{row['test'][1]:.6f}",
                "test_min_pct": f"{row['test', 'range'][0]:.6f}",
                "test_max_pct": f"{row['test', 'range'][1]:.6f}",
                "dirichlet_mean": f"{row['dirichlet'][0]:.8e}",
                "dirichlet_std": f"{row['dirichlet'][1]:.8e}",
                "dirichlet_min": f"{row['dirichlet', 'range'][0]:.8e}",
                "dirichlet_max": f"{row['dirichlet', 'range'][1]:.8e}",
                "mad_mean": f"{row['mad'][0]:.6f}",
                "mad_std": f"{row['mad'][1]:.6f}",
                "mad_min": f"{row['mad', 'range'][0]:.6f}",
                "mad_max": f"{row['mad', 'range'][1]:.6f}",
                "s_per_epoch": f"{row['sec']:.6f}",
            })


def draw():
    """Render oversmoothing.png and return summary."""
    summary = load_summary()
    write_values_csv(summary, osp.join(OUT_DIR, "values_oversmoothing.csv"))

    plt = vs.setup()
    fig = plt.figure(figsize=(vs.FIG_WIDTH_IN, 5.15), dpi=vs.FIG_DPI)
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        height_ratios=[1.25, 1.0],
        hspace=0.33,
        wspace=0.25,
        left=0.08,
        right=0.975,
        top=0.938,
        bottom=0.215,
    )

    ax_acc = fig.add_subplot(gs[0, :])
    ax_dir = fig.add_subplot(gs[1, 0])
    ax_mad = fig.add_subplot(gs[1, 1])
    axes = [ax_acc, ax_dir, ax_mad]
    ticks = sorted({value for _, value in summary})

    for ax, (key, title, title_sec, _) in zip(axes, METRICS):
        for name in MODEL_ORDER:
            color, marker, ls, lw, ms, fill_alpha = STYLE_OVERRIDES[name]
            rows = [(v, summary[n, v]) for n, v in summary if n == name]
            if not rows:
                continue
            xs = [v for v, _ in rows]
            mean = [row[key][0] for _, row in rows]
            lo = [row[key, "range"][0] for _, row in rows]
            hi = [row[key, "range"][1] for _, row in rows]
            is_open = name == "kuramoto_omega0"
            mfc = vs.BG if is_open else color
            mec = color if is_open else vs.BG
            mew = 1.2 if is_open else 0.85
            if name == "kuramoto":
                zord = 4.2
            elif name == "gcn":
                zord = 4.0 if key == "mad" else 3.8
            elif name in ("kuramoto_omega0", "diffusion"):
                zord = 3.2
            elif name == "gcnii":
                zord = 2.6
            else:
                zord = 2.4

            ax.fill_between(xs, lo, hi, color=color, alpha=fill_alpha, linewidth=0, zorder=1.5)
            ax.plot(
                xs, mean,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=ms,
                markerfacecolor=mfc,
                markeredgecolor=mec,
                markeredgewidth=mew,
                label=LEGEND_SHORT[name],
                zorder=zord,
                clip_on=(key != "mad"),
            )

        ax.set_xscale("log", base=2)
        xlim_hi = 160.0 if key == "test" else (185.0 if key == "mad" else 76.0)
        ax.set_xlim(0.85, xlim_hi)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.tick_params(labelsize=SMALL_TEXT)
        vs.set_panel_title(ax, title, title_sec, pad=6.0)

        if key == "test":
            ax.set_ylim(14, 92)
            ax.set_yticks([20, 40, 60, 80])
        elif key == "dirichlet":
            ax.set_yscale("log")
            ax.set_ylim(0.007, 0.25)
            ax.set_yticks([0.01, 0.03, 0.1])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())
        elif key == "mad":
            ax.set_ylim(-0.04, 1.05)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Direct labels at line ends in accuracy and MAD panels, plus one callout for GCN collapse
    kura_end = summary["kuramoto", 64]["test"][0]
    gcnii_end = summary["gcnii", 64]["test"][0]
    adgn_end = summary["antisymmetric", 64]["test"][0]
    ax_acc.annotate(
        "GCNII",
        xy=(64, gcnii_end),
        xytext=(6, 5.0),
        textcoords="offset points",
        fontsize=SMALL_TEXT,
        fontweight="medium",
        color=STYLE_OVERRIDES["gcnii"][0],
        ha="left",
        va="center",
    )
    ax_acc.annotate(
        "KuramotoGNN",
        xy=(64, kura_end),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=SMALL_TEXT,
        fontweight="medium",
        color=STYLE_OVERRIDES["kuramoto"][0],
        ha="left",
        va="center",
    )
    ax_acc.annotate(
        "A-DGN",
        xy=(64, adgn_end),
        xytext=(6, -4.0),
        textcoords="offset points",
        fontsize=SMALL_TEXT,
        fontweight="medium",
        color=STYLE_OVERRIDES["antisymmetric"][0],
        ha="left",
        va="center",
    )
    ax_acc.annotate(
        "GCN accuracy falls to ~24%\n(L \u2265 16)",
        xy=(16, summary["gcn", 16]["test"][0]),
        xytext=(24, 38.5),
        fontsize=SMALL_TEXT,
        color=vs.TEXT,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=vs.AXIS, lw=0.8),
    )

    ax_mad.annotate(
        "A-DGN",
        xy=(64, summary["antisymmetric", 64]["mad"][0]),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=SMALL_TEXT,
        fontweight="medium",
        color=STYLE_OVERRIDES["antisymmetric"][0],
        ha="left",
        va="center",
    )
    ax_mad.annotate(
        "GCNII",
        xy=(64, summary["gcnii", 64]["mad"][0]),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=SMALL_TEXT,
        fontweight="medium",
        color=STYLE_OVERRIDES["gcnii"][0],
        ha="left",
        va="center",
    )

    # Shared x-axis label under the bottom pair and one compact single-row legend below
    fig.text(
        0.5275, 0.130,
        "Depth L (GCN, GCNII, A-DGN) or integration time T (ODE models)",
        ha="center", va="center",
        fontsize=vs.FONT_SIZE_LABEL,
        color=vs.TEXT_SECONDARY,
    )
    handles, labels = ax_acc.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5275, 0.008),
        ncol=3,
        columnspacing=1.6,
        handlelength=2.1,
        handletextpad=0.45,
        labelspacing=0.35,
        fontsize=SMALL_TEXT,
    )

    out_path = osp.join(OUT_DIR, "oversmoothing.png")
    fig.savefig(out_path, dpi=vs.FIG_DPI)
    plt.close(fig)
    print("wrote", out_path)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.environ.get("FIG_OUT", "."),
                        help="output directory (default: $FIG_OUT, else the current directory)")
    OUT_DIR = parser.parse_args().out
    os.makedirs(OUT_DIR, exist_ok=True)
    draw()
