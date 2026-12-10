"""Draw blog Figures 4 and 5 (study_accuracy.png, study_cost.png): controlled study."""
import os
import csv
import glob
import math
import os.path as osp
import sys

import numpy as np
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter, NullLocator

import viz_style as vs

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.dirname(HERE)  # benchmark/kuramoto_gnn
STUDY_DIR = osp.join(BENCH_DIR, "study")
OUT_DIR = "."  # set from --out

for _p in (STUDY_DIR, BENCH_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blog_figures import (  # noqa: E402
    _aggregate_runs,
    _dataset_sort_key,
    _pareto_front,
    _select_family_points,
)
from report import config_name, dedupe_runs, load_jsonl  # noqa: E402

PROP_TICKS = [2 ** k for k in range(1, 9)]


def load_study_data():
    """Load final and cost JSONL records using the original study loaders."""
    final_files = sorted(glob.glob(osp.join(BENCH_DIR, "results/sherlock_S/records/final_*.jsonl")))
    cost_files = sorted(glob.glob(osp.join(BENCH_DIR, "results/sherlock_S/records/cost_final_*.jsonl")))
    raw_final = dedupe_runs(load_jsonl(final_files))
    agg, homophily = _aggregate_runs(raw_final)
    datasets = sorted(agg, key=_dataset_sort_key)
    cost_recs = load_jsonl(cost_files)
    cost_map = {
        (r["dataset"], config_name(r)): r
        for r in cost_recs
        if r.get("status") == "ok"
    }
    return agg, homophily, cost_map, datasets


def _dataset_title_parts(ds, homophily):
    name = ds.capitalize()
    hom = homophily.get(ds, float("nan"))
    if math.isfinite(hom):
        return name, f"  \u00b7  homophily {hom:.2f}"
    return name, None


def _accuracy_title_parts(ds, homophily):
    takeaway = "Coupling helps" if ds == "cora" else "Coupling hurts"
    name = ds.capitalize()
    hom = homophily.get(ds, float("nan"))
    if math.isfinite(hom):
        return takeaway, f" on {name} \u00b7 homophily {hom:.2f}"
    return takeaway, f" on {name}"


def write_accuracy_csv(agg, datasets, out_path):
    """Write study_accuracy.png plotted values to CSV."""
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "config", "prop", "test_acc_mean_pct", "test_acc_std_pct"])
        for ds in datasets:
            for cfg, ent in agg[ds].items():
                m, s = ent["test_acc"]
                writer.writerow([ds, cfg, ent["prop"], f"{100.0 * m:.6f}", f"{100.0 * s:.6f}"])


def write_cost_csv(agg, cost_map, pareto_sets, datasets, out_path):
    """Write study_cost.png plotted values and Pareto membership to CSV."""
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset", "config", "train_time_ms", "train_peak_abs_mib",
            "test_acc_mean_pct", "test_acc_std_pct", "pareto_time", "pareto_mem",
        ])
        for ds in datasets:
            for cfg, ent in agg[ds].items():
                if cfg.startswith("k0-"):
                    continue
                crec = cost_map.get((ds, cfg), {})
                tr_ms = 1000.0 * float(crec["train_time_per_epoch"])
                mem = float(crec["train_peak_abs_mib"])
                m, s = ent["test_acc"]
                pt = "yes" if cfg in pareto_sets[(ds, "train_time_per_epoch")] else "no"
                pm = "yes" if cfg in pareto_sets[(ds, "train_peak_abs_mib")] else "no"
                writer.writerow([
                    ds, cfg, f"{tr_ms:.6f}", f"{mem:.4f}",
                    f"{100.0 * m:.6f}", f"{100.0 * s:.6f}", pt, pm,
                ])


def _plot_mlp_band(ax, ds_agg):
    if "mlp" not in ds_agg:
        return None
    mean_v, std_v = ds_agg["mlp"]["test_acc"]
    m_s, s_s = mean_v * 100.0, std_v * 100.0
    color = vs.SERIES["mlp"][0]
    ax.axhline(
        m_s, color=color, linestyle="--", linewidth=1.3,
        label="MLP (no propagation)", zorder=2,
    )
    ax.axhspan(m_s - s_s, m_s + s_s, color=color, alpha=0.11, linewidth=0, zorder=1)
    return m_s, s_s


def draw_accuracy(agg, homophily, datasets):
    """Render study_accuracy.png."""
    write_accuracy_csv(agg, datasets, osp.join(OUT_DIR, "values_study_accuracy.csv"))

    cora_k1_t8 = agg["cora"]["kuramoto-8"]["test_acc"][0] * 100.0
    cora_k0_t8 = agg["cora"]["k0-8"]["test_acc"][0] * 100.0
    actor_k1_t8 = agg["actor"]["kuramoto-8"]["test_acc"][0] * 100.0
    actor_k0_t8 = agg["actor"]["k0-8"]["test_acc"][0] * 100.0
    assert cora_k1_t8 > cora_k0_t8, (
        f"Expected K=1 > K=0 on Cora at T=8, got {cora_k1_t8:.2f}% vs {cora_k0_t8:.2f}%"
    )
    assert actor_k1_t8 < actor_k0_t8, (
        f"Expected K=1 < K=0 on Actor at T=8, got {actor_k1_t8:.2f}% vs {actor_k0_t8:.2f}%"
    )

    plt = vs.setup()

    fig, axes = plt.subplots(
        1, len(datasets),
        figsize=(vs.FIG_WIDTH_IN, 3.05),
        dpi=vs.FIG_DPI,
        squeeze=False,
    )
    fig.subplots_adjust(left=0.082, right=0.975, bottom=0.185, top=0.88, wspace=0.15)

    series_order = [
        ("mlp", None),
        ("gcn", "GCN"),
        ("kuramoto", "KuramotoGNN (K = 1)"),
        ("kuramoto_s05", "KuramotoGNN, step 0.5"),
        ("k0", "K = 0 control"),
    ]

    for col, ds in enumerate(datasets):
        ax = axes[0, col]
        mlp_res = _plot_mlp_band(ax, agg[ds])
        plotted = {}
        for fam, leg_label in series_order[1:]:
            pts = _select_family_points(agg[ds], fam)
            if not pts:
                continue
            color, marker, ls, _ = vs.SERIES[fam]
            xs = np.array([p[2] for p in pts], dtype=float)
            ys = np.array([p[4]["test_acc"][0] * 100.0 for p in pts], dtype=float)
            es = np.array([p[4]["test_acc"][1] * 100.0 for p in pts], dtype=float)
            if fam == "kuramoto_s05":
                mfc, mec, mew = "none", color, 1.35
                zord = 4.5
            elif fam == "k0":
                mfc, mec, mew = vs.BG, color, 1.3
                zord = 3.2
            else:
                mfc, mec, mew = color, vs.BG, 0.9
                zord = 3.8 if fam == "kuramoto" else 3.5

            ax.errorbar(
                xs, ys, yerr=es,
                color=color, marker=marker, linestyle=ls,
                markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew,
                capsize=2.5, elinewidth=1.1, label=leg_label, zorder=zord,
            )
            plotted[fam] = {p[0]: (x, y, e) for x, y, e, p in zip(xs, ys, es, pts)}

        ax.set_xscale("log", base=2)
        ax.set_xticks(PROP_TICKS, [str(t) for t in PROP_TICKS])
        ax.minorticks_off()
        ax.set_xlim(1.5, 340.0)
        title_p, title_s = _accuracy_title_parts(ds, homophily)
        vs.set_panel_title(ax, title_p, title_s, pad=7.0)
        if col == 0:
            ax.set_ylabel("Test accuracy (%)")
            ax.set_ylim(14, 94)
            ax.set_yticks([20, 40, 60, 80])
        else:
            ax.set_ylim(21.0, 39.8)
            ax.set_yticks([25, 30, 35])

        gcn_pts = plotted["gcn"]
        kur_pts = plotted["kuramoto"]
        s05_pts = plotted["kuramoto_s05"]
        k0_pts = plotted["k0"]
        mlp_mean = mlp_res[0]

        if ds == "cora":
            # Endpoint labels
            ax.annotate(
                "L = 2", xy=(gcn_pts[2][0], gcn_pts[2][1] - gcn_pts[2][2]),
                xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT,
            )
            ax.annotate(
                "L = 16", xy=(gcn_pts[16][0], gcn_pts[16][1] - gcn_pts[16][2]),
                xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT,
            )
            ax.annotate(
                "T = 4", xy=(kur_pts[4][0], kur_pts[4][1] - kur_pts[4][2]),
                xytext=(0, -5), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT,
            )
            ax.annotate(
                "T = 32", xy=(kur_pts[32][0], kur_pts[32][1] + kur_pts[32][2]),
                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT,
            )
            ax.annotate(
                f"{kur_pts[8][1]:.1f}%",
                xy=(kur_pts[8][0], kur_pts[8][1] - kur_pts[8][2]),
                xytext=(0, -5), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["kuramoto"][0],
            )
            ax.annotate(
                f"{k0_pts[8][1]:.1f}%",
                xy=(k0_pts[8][0], k0_pts[8][1] - k0_pts[8][2]),
                xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["k0"][0],
            )
            # Direct series labels
            ax.text(
                10.2, 47.0, "GCN",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["gcn"][0], ha="right", va="center",
            )
            ax.text(
                23.0, 85.8, "KuramotoGNN",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["kuramoto"][0], ha="center", va="bottom",
            )
            ax.annotate(
                "K = 0 control",
                xy=(k0_pts[32][0], k0_pts[32][1] - k0_pts[32][2]),
                xytext=(0, -4), textcoords="offset points",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["k0"][0], ha="center", va="top",
            )
            ax.text(
                275.0, mlp_mean + 1.5, "MLP",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["mlp"][0], ha="right", va="bottom",
            )
            ax.annotate(
                "step 0.5",
                xy=(s05_pts[32][0], s05_pts[32][1] - s05_pts[32][2]),
                xytext=(240.0, 72.5),
                ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["kuramoto"][0],
                arrowprops=dict(arrowstyle="-", color=vs.AXIS, lw=0.75),
            )
        else:
            ax.annotate(
                "L = 2", xy=(gcn_pts[2][0], gcn_pts[2][1] - gcn_pts[2][2]),
                xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT,
            )
            ax.annotate(
                "L = 16", xy=(gcn_pts[16][0], gcn_pts[16][1] - gcn_pts[16][2]),
                xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT,
            )
            ax.annotate(
                "T = 4", xy=(kur_pts[4][0], kur_pts[4][1] - kur_pts[4][2]),
                xytext=(-3, -4), textcoords="offset points", ha="right", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT,
            )
            ax.annotate(
                "T = 32", xy=(kur_pts[32][0], kur_pts[32][1] - kur_pts[32][2]),
                xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT,
            )
            ax.annotate(
                f"{k0_pts[8][1]:.1f}%",
                xy=(k0_pts[8][0], k0_pts[8][1] + k0_pts[8][2]),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["k0"][0],
            )
            ax.annotate(
                f"{kur_pts[8][1]:.1f}%",
                xy=(kur_pts[8][0], kur_pts[8][1] - kur_pts[8][2]),
                xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["kuramoto"][0],
            )
            ax.text(
                6.2, 28.0, "GCN",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["gcn"][0], ha="left", va="bottom",
            )
            ax.text(
                54.0, 28.6, "KuramotoGNN",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["kuramoto"][0], ha="center", va="top",
            )
            ax.annotate(
                "K = 0 control",
                xy=(k0_pts[4][0], k0_pts[4][1]),
                xytext=(10.5, 34.4),
                ha="right", va="center",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["k0"][0],
                arrowprops=dict(arrowstyle="-", color=vs.AXIS, lw=0.75),
            )
            ax.text(
                275.0, mlp_mean + 1.35, "MLP",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["mlp"][0], ha="right", va="bottom",
            )
            ax.annotate(
                "step 0.5",
                xy=(s05_pts[32][0], s05_pts[32][1] - s05_pts[32][2]),
                xytext=(235.0, 28.8),
                ha="center", va="top",
                fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                color=vs.SERIES["kuramoto"][0],
                arrowprops=dict(arrowstyle="-", color=vs.AXIS, lw=0.75),
            )

    pos0 = axes[0, 0].get_position()
    pos1 = axes[0, 1].get_position()
    fig.text(
        0.5 * (pos0.x0 + pos1.x1), 0.04,
        "Propagation operations per forward pass",
        ha="center", va="center",
        fontsize=vs.FONT_SIZE_LABEL,
        color=vs.TEXT_SECONDARY,
    )

    out_path = osp.join(OUT_DIR, "study_accuracy.png")
    fig.savefig(out_path, dpi=vs.FIG_DPI)
    plt.close(fig)
    print("wrote", out_path)


def _draw_cost_figure(agg, homophily, cost_map, datasets, c_key, x_label, x_scale, out_name):
    """Render one 2-panel accuracy-vs-cost figure and return its Pareto sets."""
    plt = vs.setup()
    fig, axes = plt.subplots(
        1, len(datasets),
        figsize=(vs.FIG_WIDTH_IN, 2.90),
        dpi=vs.FIG_DPI,
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.082, right=0.975, bottom=0.195, top=0.875, wspace=0.15,
    )
    pareto_sets = {}

    for col, ds in enumerate(datasets):
        ax = axes[0, col]
        pts = []
        by_cfg = {}
        for cfg, m_dict in agg[ds].items():
            if cfg.startswith("k0-"):
                continue
            crec = cost_map.get((ds, cfg))
            if crec is None or crec.get(c_key) is None:
                continue
            x_val = float(crec[c_key]) * x_scale
            y_mean, y_std = m_dict["test_acc"]
            y_pp, e_pp = y_mean * 100.0, y_std * 100.0
            if cfg == "mlp":
                fam = "mlp"
            elif cfg.startswith("gcn-"):
                fam = "gcn"
            elif cfg.endswith("-s0.5"):
                fam = "kuramoto_s05"
            else:
                fam = "kuramoto"

            color, marker, _, _ = vs.SERIES[fam]
            if fam == "kuramoto_s05":
                mfc, mec, mew, zord = "none", color, 1.35, 4.5
            else:
                mfc, mec, mew, zord = color, vs.BG, 0.9, 3.5

            ax.errorbar(
                [x_val], [y_pp], yerr=[e_pp],
                color=color, marker=marker, linestyle="none",
                markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew,
                capsize=2.5, elinewidth=1.1, zorder=zord,
            )
            pts.append((x_val, y_pp, cfg))
            by_cfg[cfg] = (x_val, y_pp, e_pp)

        # Connected scatter lines for GCN L-sweep and KuramotoGNN step-1 T-sweep
        gcn_sweep = [by_cfg[c] for c in ("gcn-2", "gcn-4", "gcn-8", "gcn-16") if c in by_cfg]
        if len(gcn_sweep) > 1:
            ax.plot(
                [p[0] for p in gcn_sweep], [p[1] for p in gcn_sweep],
                color=vs.SERIES["gcn"][0], linewidth=1.15, linestyle="-", zorder=2.8,
            )
        kura_sweep = [by_cfg[c] for c in ("kuramoto-4", "kuramoto-8", "kuramoto-16", "kuramoto-32") if c in by_cfg]
        if len(kura_sweep) > 1:
            ax.plot(
                [p[0] for p in kura_sweep], [p[1] for p in kura_sweep],
                color=vs.SERIES["kuramoto"][0], linewidth=1.15, linestyle="-", zorder=2.8,
            )

        front = _pareto_front([(x, y) for x, y, _ in pts])
        front_xy = set(front)
        pareto_sets[(ds, c_key)] = {cfg for x, y, cfg in pts if (x, y) in front_xy}
        if front:
            ax.plot(
                [p[0] for p in front], [p[1] for p in front],
                color=vs.TEXT, linestyle="--", linewidth=1.1,
                marker="o", markersize=9.2, markerfacecolor="none",
                markeredgecolor=vs.TEXT, markeredgewidth=1.05,
                zorder=2.5,
            )

        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        if c_key == "train_time_per_epoch":
            if ds == "cora":
                ax.set_xlim(1.8, 220.0)
                ticks = [2, 5, 10, 20, 50, 100, 200]
            else:
                ax.set_xlim(1.8, 450.0)
                ticks = [2, 5, 10, 20, 50, 100, 200, 400]
        else:
            if ds == "cora":
                ax.set_xlim(75.0, 2800.0)
                ticks = [100, 200, 500, 1000, 2000]
            else:
                ax.set_xlim(90.0, 14500.0)
                ticks = [100, 300, 1000, 3000, 10000]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1000 else f"{v:g}"))

        if col == 0:
            ax.set_ylabel("Test accuracy (%)")
            ax.set_ylim(16, 95)
            ax.set_yticks([20, 40, 60, 80])
        else:
            ax.set_ylim(21.0, 39.8)
            ax.set_yticks([25, 30, 35])

        title_p, title_s = _dataset_title_parts(ds, homophily)
        vs.set_panel_title(ax, title_p, title_s, pad=7.0)

        def _lbl(cfg, text, dx, dy, ha, va, use_err=True, color=vs.TEXT, fw="normal", arrow=False):
            xv, yv, ev = by_cfg[cfg]
            ay = yv + ev if (use_err and dy > 0) else (yv - ev if (use_err and dy < 0) else yv)
            kw = dict(arrowprops=dict(arrowstyle="-", color=vs.AXIS, lw=0.75)) if arrow else {}
            ax.annotate(
                text, xy=(xv, ay), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va=va, fontsize=vs.FONT_SIZE_ANNOTATION, fontweight=fw, color=color, **kw,
            )

        if ds == "cora":
            if c_key == "train_time_per_epoch":
                _lbl("mlp", "MLP", 7, -1, "left", "center", use_err=False, color=vs.SERIES["mlp"][0], fw="medium")
                _lbl("gcn-2", "GCN-2", 0, 5, "center", "bottom", color=vs.SERIES["gcn"][0], fw="medium")
                _lbl("kuramoto-4", "T = 4", 0, -4, "center", "top")
                _lbl("kuramoto-8", "T = 8", 0, 6, "center", "bottom")
                _lbl("kuramoto-32-s0.5", "step 0.5", 0, -14, "center", "top", color=vs.SERIES["kuramoto"][0], fw="medium", arrow=True)
                ax.text(
                    70.0, 86.2, "KuramotoGNN",
                    fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                    color=vs.SERIES["kuramoto"][0], ha="center", va="bottom",
                )
                # The front joins tested mean results; the label sits in open
                # space with a leader to the MLP-GCN-2 segment.
                ax.annotate(
                    "Pareto front\n(means)",
                    xy=(4.55, 74.4), xytext=(5.5, 42.0),
                    fontsize=vs.FONT_SIZE_ANNOTATION - 1.0, fontweight="normal",
                    fontstyle="italic", color=vs.TEXT_SECONDARY,
                    ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=vs.AXIS, lw=0.8,
                                    shrinkA=1, shrinkB=2),
                )
            else:
                _lbl("mlp", "MLP", -3, -6, "center", "top", use_err=True, color=vs.SERIES["mlp"][0], fw="medium")
                _lbl("gcn-2", "GCN-2", 0, 5, "center", "bottom", color=vs.SERIES["gcn"][0], fw="medium")
                _lbl("kuramoto-4", "T = 4", 0, 6, "center", "bottom")
                _lbl("kuramoto-8", "T = 8", 0, 6, "center", "bottom")
                _lbl("kuramoto-32-s0.5", "step 0.5", 0, -14, "center", "top", color=vs.SERIES["kuramoto"][0], fw="medium", arrow=True)
                ax.text(
                    820.0, 86.2, "KuramotoGNN",
                    fontsize=vs.FONT_SIZE_ANNOTATION, fontweight="medium",
                    color=vs.SERIES["kuramoto"][0], ha="center", va="bottom",
                )
                ax.text(
                    175.0, 77.5, "Pareto front\n(means)",
                    fontsize=vs.FONT_SIZE_ANNOTATION - 1.0, fontweight="normal",
                    fontstyle="italic", color=vs.TEXT_SECONDARY,
                    ha="center", va="top",
                )
        else:
            _lbl("mlp", "MLP", 7, 1, "left", "center", use_err=False, color=vs.SERIES["mlp"][0], fw="medium")
            _lbl("gcn-2", "GCN-2", 6, 0, "left", "center", use_err=False, color=vs.SERIES["gcn"][0], fw="medium")
            _lbl("kuramoto-4", "T = 4", 0, 4, "center", "bottom")
            _lbl("kuramoto-8", "T = 8", 0, 4, "center", "bottom")

    pos0 = axes[0, 0].get_position()
    pos1 = axes[0, 1].get_position()
    fig.text(
        0.5 * (pos0.x0 + pos1.x1), 0.042,
        x_label,
        ha="center", va="center",
        fontsize=vs.FONT_SIZE_LABEL,
        color=vs.TEXT_SECONDARY,
    )

    out_path = osp.join(OUT_DIR, out_name)
    fig.savefig(out_path, dpi=vs.FIG_DPI)
    plt.close(fig)
    print("wrote", out_path)
    return pareto_sets


def draw_cost(agg, homophily, cost_map, datasets):
    """Render study_cost.png (time) and study_cost_memory.png (memory)."""
    pareto_sets = {}
    pareto_sets.update(_draw_cost_figure(
        agg, homophily, cost_map, datasets,
        "train_time_per_epoch", "Training time per epoch (ms)", 1000.0,
        "study_cost.png",
    ))
    pareto_sets.update(_draw_cost_figure(
        agg, homophily, cost_map, datasets,
        "train_peak_abs_mib", "Peak training memory (MiB)", 1.0,
        "study_cost_memory.png",
    ))
    write_cost_csv(
        agg, cost_map, pareto_sets, datasets,
        osp.join(OUT_DIR, "values_study_cost.csv"),
    )


def draw():
    agg, homophily, cost_map, datasets = load_study_data()
    draw_accuracy(agg, homophily, datasets)
    draw_cost(agg, homophily, cost_map, datasets)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.environ.get("FIG_OUT", "."),
                        help="output directory (default: $FIG_OUT, else the current directory)")
    OUT_DIR = parser.parse_args().out
    os.makedirs(OUT_DIR, exist_ok=True)
    draw()
