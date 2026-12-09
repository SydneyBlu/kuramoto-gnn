"""Generate publication-ready blog figures and check tables for the study.

Accuracy, spread S, and separation J plot mean +/- sample std (ddof=1).
Normalized Dirichlet ratio R in study_representation.png plots the mean
with asymmetric min-to-max error bars over the runs so bounds stay
strictly positive on the log y-axis.

CLI:
    blog_figures.py --final <files...> --cost <files...> --outdir <dir>
"""
import argparse
import math
import os
import os.path as osp
import sys

import numpy as np

STUDY_DIR = osp.dirname(osp.realpath(__file__))
BENCH_DIR = osp.dirname(STUDY_DIR)
for _path in (STUDY_DIR, BENCH_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plot_style import SERIES, TEXT, TEXT_SECONDARY, setup  # noqa: E402
from report import config_name, dedupe_runs, load_jsonl  # noqa: E402

DATASET_ORDER = ("cora", "actor")
FIG_WIDTH_IN = 6.8
FIG_DPI = 240
PROP_TICKS = [2 ** k for k in range(1, 9)]
PROP_LABEL = (
    "Propagation operations per forward pass (L for GCN, 4T/step for RK4)"
)
K0_COLOR = "#9c6630"


def _dataset_sort_key(name):
    """Order Cora first, then Actor, then unknown datasets alphabetically."""
    low = name.lower()
    if low in DATASET_ORDER:
        return (0, DATASET_ORDER.index(low), name)
    return (1, 0, name)


def _mean_std(values):
    """Return sample mean and sample standard deviation (ddof=1)."""
    clean = [
        float(v) for v in values
        if v is not None and math.isfinite(float(v))
    ]
    if not clean:
        return float("nan"), float("nan")
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) >= 2 else 0.0
    return mean, std


def _min_max(values):
    """Return minimum and maximum of finite values."""
    clean = [
        float(v) for v in values
        if v is not None and math.isfinite(float(v))
    ]
    if not clean:
        return float("nan"), float("nan")
    return float(min(clean)), float(max(clean))


def _aggregate_runs(final_recs):
    """Aggregate stats, R min/max, homophily, and prop count per config."""
    grouped = {}
    for rec in final_recs:
        if rec.get("phase") != "final" or rec.get("status") != "ok":
            continue
        grouped.setdefault(rec["dataset"], {}).setdefault(
            config_name(rec), []
        ).append(rec)

    agg = {}
    homophily = {}
    for ds in sorted(grouped, key=_dataset_sort_key):
        agg[ds] = {}
        hom_vals = []
        for cfg, recs in grouped[ds].items():
            entry = {
                "n_ok": len(recs),
                "prop": int(recs[0]["propagations_per_forward"]),
            }
            for metric in ("test_acc", "S", "R", "J"):
                entry[metric] = _mean_std([r.get(metric) for r in recs])
            entry["R_minmax"] = _min_max([r.get("R") for r in recs])
            agg[ds][cfg] = entry
            for rec in recs:
                hom = rec.get("homophily")
                if hom is not None and math.isfinite(float(hom)):
                    hom_vals.append(float(hom))
        homophily[ds] = hom_vals[0] if hom_vals else float("nan")
    return agg, homophily


def _dataset_title(ds, homophily):
    """Format dataset panel title with edge homophily rounded to 2 decimals."""
    name = ds.capitalize()
    hom = homophily.get(ds, float("nan"))
    if math.isfinite(hom):
        return f"{name} (edge homophily {hom:.2f})"
    return name


def _series_specs():
    """Return plotting metadata for propagation-axis series."""
    gcn_color, gcn_marker, gcn_label = SERIES["gcn"]
    kura_color = SERIES["kuramoto"][0]
    return [
        ("gcn", "gcn-", gcn_color, gcn_marker, "-", gcn_label, True),
        ("kuramoto", "kuramoto-", kura_color, "o", "-",
         "KuramotoGNN (K = 1)", True),
        ("kuramoto_s05", "kuramoto-", kura_color, "D", "none",
         "KuramotoGNN, step 0.5", False),
        ("k0", "k0-", K0_COLOR, "s", "-", "K = 0 control", False),
    ]


def _select_family_points(ds_agg, fam):
    """Extract sorted (order, cfg, prop, tag, entry) tuples for a family."""
    pts = []
    for cfg, entry in ds_agg.items():
        if fam == "gcn" and cfg.startswith("gcn-"):
            order = int(cfg.split("-")[1])
            tag = f"L={order}"
        elif (
            fam == "kuramoto"
            and cfg.startswith("kuramoto-")
            and "-s" not in cfg
        ):
            order = int(cfg.split("-")[1])
            tag = f"T={order}"
        elif fam == "kuramoto_s05" and cfg.endswith("-s0.5"):
            order = int(cfg.split("-")[1])
            tag = f"T={order} (step 0.5)"
        elif fam == "k0" and cfg.startswith("k0-"):
            order = int(cfg.split("-")[1])
            tag = f"K0-{order}"
        else:
            continue
        pts.append((order, cfg, entry["prop"], tag, entry))
    pts.sort(key=lambda item: (item[2], item[0]))
    return pts


def _plot_mlp_band(ax, ds_agg, metric, scale=1.0):
    """Plot MLP mean line and ±1 sample std shaded band."""
    if "mlp" not in ds_agg:
        return
    mean_v, std_v = ds_agg["mlp"][metric]
    if not math.isfinite(mean_v):
        return
    m_s, s_s = mean_v * scale, std_v * scale
    ax.axhline(
        m_s,
        color=TEXT_SECONDARY,
        linestyle="--",
        linewidth=1.2,
        label="MLP (no propagation)",
        zorder=2,
    )
    ax.axhspan(
        m_s - s_s, m_s + s_s, color=TEXT_SECONDARY, alpha=0.14, linewidth=0
    )


def _plot_prop_panel(ax, ds_agg, metric, scale=1.0, log_y=False):
    """Plot MLP band and GCN/Kuramoto/step-0.5/K0 vs propagation ops."""
    _plot_mlp_band(ax, ds_agg, metric, scale=scale)
    if log_y:
        ax.axhline(
            1.0, color=TEXT_SECONDARY, linestyle=":", linewidth=0.9, zorder=1
        )
    plotted = {}
    for fam, _, color, marker, ls, label, filled in _series_specs():
        pts = _select_family_points(ds_agg, fam)
        if not pts:
            continue
        xs = np.array([p[2] for p in pts], dtype=float)
        ys = np.array([p[4][metric][0] * scale for p in pts], dtype=float)
        es = np.array([p[4][metric][1] * scale for p in pts], dtype=float)
        if metric == "R":
            mins = np.array(
                [p[4]["R_minmax"][0] * scale for p in pts], dtype=float
            )
            maxs = np.array(
                [p[4]["R_minmax"][1] * scale for p in pts], dtype=float
            )
            yerr = np.vstack([
                np.maximum(0.0, ys - mins),
                np.maximum(0.0, maxs - ys),
            ])
        else:
            yerr = es
        if filled:
            mfc, mec, mew = color, "white", 0.8
        else:
            mfc = "none" if fam == "kuramoto_s05" else "white"
            mec, mew = color, 1.15
        zord = 3
        if fam == "kuramoto_s05":
            zord = 4
        elif fam == "kuramoto":
            zord = 3.5
        ax.errorbar(
            xs,
            ys,
            yerr=yerr,
            color=color,
            marker=marker,
            linestyle=ls,
            markerfacecolor=mfc,
            markeredgecolor=mec,
            markeredgewidth=mew,
            capsize=2.5,
            label=label,
            zorder=zord,
        )
        plotted[fam] = [(x, y, e, p[3]) for x, y, e, p in zip(xs, ys, es, pts)]

    ax.set_xscale("log", base=2)
    ax.set_xticks(PROP_TICKS, [str(t) for t in PROP_TICKS])
    ax.minorticks_off()
    ax.set_xlim(1.6, 320.0)
    if log_y:
        ax.set_yscale("log")
        from matplotlib.ticker import FuncFormatter, NullFormatter

        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    return plotted


def _annotate_point(ax, x, y, err, text, dx, dy, ha, va, fontsize=7.5):
    """Place a direct text label anchored to a point or its error bar cap."""
    anchor_y = y + err if dy > 0 else (y - err if dy < 0 else y)
    ax.annotate(
        text,
        (x, anchor_y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=TEXT,
    )


def _label_accuracy_panel(ax, ds, plotted):
    """Place GCN labels below and KuramotoGNN above, with overrides."""
    gcn_overrides = {
        ("cora", "L=2"): (0, -3, "center", "top", None),
        ("cora", "L=4"): (-2, -3, "right", "top", None),
        ("cora", "L=8"): (-3, -2, "right", "top", None),
        ("cora", "L=16"): (0, -3, "center", "top", None),
        ("actor", "L=2"): (0, -3, "center", "top", None),
        ("actor", "L=4"): (-2, -3, "right", "top", None),
        ("actor", "L=8"): (0, -3, "center", "top", None),
        ("actor", "L=16"): (0, -3, "center", "top", None),
    }
    for x, y, err, tag in plotted.get("gcn", []):
        dx, dy, ha, va, err_ovr = gcn_overrides.get(
            (ds, tag), (0, -3, "center", "top", None)
        )
        use_err = err if err_ovr is None else err_ovr
        _annotate_point(ax, x, y, use_err, tag, dx, dy, ha, va)

    # On Actor, K=0 control and MLP sit directly above KuramotoGNN,
    # so override KuramotoGNN labels to sit below their points.
    s05_map = {x: (y, err) for x, y, err, _ in plotted.get("kuramoto_s05", [])}
    kura_overrides = {
        ("cora", "T=16"): (0, 3, "center", "bottom"),
        ("actor", "T=4"): (0, -3, "center", "top"),
        ("actor", "T=8"): (0, -3, "center", "top"),
        ("actor", "T=16"): (0, -3, "center", "top"),
        ("actor", "T=32"): (0, -3, "center", "top"),
    }
    for x, y, err, tag in plotted.get("kuramoto", []):
        dx, dy, ha, va = kura_overrides.get(
            (ds, tag), (0, 3, "center", "bottom")
        )
        anchor_y, use_err = y, err
        if x in s05_map:
            sy, serr = s05_map[x]
            if dy > 0:
                hi = max(y + err, sy + serr)
                anchor_y, use_err = hi, 0.0
            else:
                lo = min(y - err, sy - serr)
                anchor_y, use_err = lo, 0.0
        _annotate_point(ax, x, anchor_y, use_err, tag, dx, dy, ha, va)


def _legend_order(handles, labels):
    """Deduplicate and order legend entries consistently across figures."""
    wanted = [
        "MLP (no propagation)",
        "GCN",
        "KuramotoGNN (K = 1)",
        "KuramotoGNN, step 0.5",
        "K = 0 control",
        "Pareto front",
    ]
    by_lbl = {}
    for h, lbl in zip(handles, labels):
        if lbl not in by_lbl:
            by_lbl[lbl] = h
    out_h, out_l = [], []
    for lbl in wanted:
        if lbl in by_lbl:
            out_h.append(by_lbl[lbl])
            out_l.append(lbl)
    return out_h, out_l


def _collect_text_boxes(fig, renderer):
    """Collect window extents of all visible text, title, tick, and legend."""
    boxes = []
    seen = set()

    def _add(kind, desc, artist):
        if artist is None or id(artist) in seen or not artist.get_visible():
            return
        seen.add(id(artist))
        if hasattr(artist, "get_text") and not artist.get_text().strip():
            return
        boxes.append((kind, desc, artist.get_window_extent(renderer)))

    for idx, ax in enumerate(fig.axes):
        for txt in ax.texts:
            _add("annotation", f"ax{idx}:{txt.get_text()!r}", txt)
        for t_art in (ax.title, ax._left_title, ax._right_title):
            _add("title", f"ax{idx}:title", t_art)
        _add("axis_label", f"ax{idx}:xlabel", ax.xaxis.label)
        _add("axis_label", f"ax{idx}:ylabel", ax.yaxis.label)

        lo_x, hi_x = sorted(ax.get_xlim())
        for tick in ax.xaxis.get_major_ticks():
            loc = tick.get_loc()
            if lo_x - 1e-9 <= loc <= hi_x + 1e-9:
                _add(
                    "tick",
                    f"ax{idx}:xtick:{tick.label1.get_text()!r}",
                    tick.label1,
                )
        lo_y, hi_y = sorted(ax.get_ylim())
        for tick in ax.yaxis.get_major_ticks():
            loc = tick.get_loc()
            if lo_y - 1e-9 <= loc <= hi_y + 1e-9:
                _add(
                    "tick",
                    f"ax{idx}:ytick:{tick.label1.get_text()!r}",
                    tick.label1,
                )
        leg = ax.get_legend()
        if leg is not None:
            _add("legend", f"ax{idx}:legend", leg)

    for txt in fig.texts:
        _add("fig_text", f"fig:{txt.get_text()!r}", txt)
    for attr in ("_supxlabel", "_supylabel"):
        _add("fig_text", f"fig:{attr}", getattr(fig, attr, None))
    for l_idx, leg in enumerate(fig.legends):
        _add("legend", f"fig:legend{l_idx}", leg)
    return boxes


def _boxes_overlap(b1, b2):
    """Return True if two Bbox instances share strictly positive area."""
    return (
        b1.x0 < b2.x1
        and b1.x1 > b2.x0
        and b1.y0 < b2.y1
        and b1.y1 > b2.y0
    )


def _check_figure_overlaps(fig, fig_name):
    """Draw figure, verify all label boxes stay inside and non-overlapping."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    boxes = _collect_text_boxes(fig, renderer)

    oob = []
    for kind, desc, bbox in boxes:
        if (
            bbox.x0 < fig_bbox.x0
            or bbox.y0 < fig_bbox.y0
            or bbox.x1 > fig_bbox.x1
            or bbox.y1 > fig_bbox.y1
        ):
            oob.append(
                f"{kind}({desc}) bbox=({bbox.x0:.1f},{bbox.y0:.1f},"
                f"{bbox.x1:.1f},{bbox.y1:.1f}) outside "
                f"({fig_bbox.x0:.1f},{fig_bbox.y0:.1f},"
                f"{fig_bbox.x1:.1f},{fig_bbox.y1:.1f})"
            )

    overlaps = []
    for i in range(len(boxes)):
        k1, d1, b1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            k2, d2, b2 = boxes[j]
            if _boxes_overlap(b1, b2):
                overlaps.append(f"{k1}({d1}) <-> {k2}({d2})")

    # Also verify texts within each legend do not collide with each other.
    for l_idx, leg in enumerate(fig.legends):
        l_texts = [
            (t.get_text(), t.get_window_extent(renderer))
            for t in leg.get_texts()
            if t.get_visible() and t.get_text().strip()
        ]
        for i in range(len(l_texts)):
            for j in range(i + 1, len(l_texts)):
                if _boxes_overlap(l_texts[i][1], l_texts[j][1]):
                    overlaps.append(
                        f"legend{l_idx}:{l_texts[i][0]!r} <-> "
                        f"{l_texts[j][0]!r}"
                    )

    if oob or overlaps:
        issues = "; ".join(oob + overlaps)
        raise RuntimeError(f"Layout check failed for {fig_name}: {issues}")

    msg = (
        f"[overlap-check] {fig_name}: {len(boxes)} boxes checked, "
        f"0 overlaps, 0 out-of-bounds"
    )
    print(msg)
    return msg


def _make_accuracy_figure(plt, agg, homophily, datasets, outdir):
    """Write study_accuracy.png (1x2 test accuracy vs propagation)."""
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(FIG_WIDTH_IN, 3.20),
        dpi=FIG_DPI,
        squeeze=False,
    )
    for col, ds in enumerate(datasets):
        ax = axes[0, col]
        plotted = _plot_prop_panel(ax, agg[ds], "test_acc", scale=100.0)
        ax.margins(y=0.18)
        _label_accuracy_panel(ax, ds, plotted)
        ax.set_title(_dataset_title(ds, homophily))
        if col == 0:
            ax.set_ylabel("Test accuracy (%)")

    handles, labels = [], []
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
    handles, labels = _legend_order(handles, labels)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=8.5,
    )
    fig.supxlabel(PROP_LABEL, fontsize=9, color=TEXT_SECONDARY, y=0.03)
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 0.84))
    _check_figure_overlaps(fig, "study_accuracy.png")
    path = osp.join(outdir, "study_accuracy.png")
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def _make_representation_figure(plt, agg, homophily, datasets, outdir):
    """Write study_representation.png (2x3 S, R, J vs propagation)."""
    metrics = [
        ("S", "Relative spread S", False),
        ("R", "Edge / random-pair ratio R", True),
        ("J", "Class separation J (test nodes)", False),
    ]
    fig, axes = plt.subplots(
        len(datasets),
        len(metrics),
        figsize=(FIG_WIDTH_IN, 5.2),
        dpi=FIG_DPI,
        squeeze=False,
    )
    for row, ds in enumerate(datasets):
        for col, (m_key, col_title, log_y) in enumerate(metrics):
            ax = axes[row, col]
            _plot_prop_panel(ax, agg[ds], m_key, log_y=log_y)
            ax.margins(y=0.18)
            if row == 0:
                ax.set_title(col_title, fontsize=8.5, pad=6, loc="center")
            ax.tick_params(axis="x", labelsize=7.5)
            ax.tick_params(axis="y", labelsize=8)

    handles, labels = [], []
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
    handles, labels = _legend_order(handles, labels)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=8.5,
    )
    fig.supxlabel(PROP_LABEL, fontsize=9, color=TEXT_SECONDARY, y=0.02)
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.11,
        top=0.80,
        wspace=0.26,
        hspace=0.42,
    )
    for row, ds in enumerate(datasets):
        bbox = axes[row, 0].get_position()
        y_off = 0.055 if row == 0 else 0.022
        fig.text(
            bbox.x0,
            bbox.y1 + y_off,
            _dataset_title(ds, homophily),
            fontsize=9.5,
            color=TEXT,
            ha="left",
            va="bottom",
        )
    _check_figure_overlaps(fig, "study_representation.png")
    path = osp.join(outdir, "study_representation.png")
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def _cost_tag(cfg):
    """Return short display tag for a configuration on cost plots."""
    if cfg == "mlp":
        return "MLP"
    if cfg.startswith("gcn-"):
        return f"L={cfg.split('-')[1]}"
    if cfg.endswith("-s0.5"):
        return f"T={cfg.split('-')[1]}\n(step 0.5)"
    return f"T={cfg.split('-')[1]}"


def _pareto_front(points):
    """Return Pareto-optimal (x, y) points maximizing y, minimizing x."""
    ordered = sorted(points, key=lambda p: (p[0], -p[1]))
    front = []
    best_y = -float("inf")
    for x, y in ordered:
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def _format_log10_xaxis(ax):
    """Format log-10 x-axis with clean plain-number tick labels."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_xscale("log")
    lo_x, hi_x = ax.get_xlim()
    decades = [
        10 ** k for k in range(-12, 13) if lo_x <= 10 ** k <= hi_x
    ]
    subs = (1.0, 2.0, 5.0) if len(decades) <= 2 else (1.0,)
    ticks = [
        m * (10 ** k)
        for k in range(-12, 13)
        for m in subs
        if lo_x <= m * (10 ** k) <= hi_x
    ]
    if len(ticks) < 3:
        subs = (1.0, 1.5, 2.0, 3.0, 5.0, 7.0)
    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=subs))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _merge_cost_points(entries):
    """Group points with matching cost and accuracy into merged labels."""
    groups = []
    for entry in entries:
        x_val, y_val = entry[1], entry[2]
        placed = False
        for grp in groups:
            gx, gy = grp[0][1], grp[0][2]
            same_x = (
                x_val > 0
                and gx > 0
                and abs(math.log10(x_val) - math.log10(gx)) < 0.03
            )
            if same_x and abs(y_val - gy) < 3.0:
                grp.append(entry)
                placed = True
                break
        if not placed:
            groups.append([entry])

    merged = []
    for grp in groups:
        grp.sort(
            key=lambda e: (e[0].endswith("-s0.5"), int(e[0].split("-")[1])
                           if "-" in e[0] else 0)
        )
        tags = []
        for entry in grp:
            if entry[4] not in tags:
                tags.append(entry[4])
        mx = math.exp(sum(math.log(e[1]) for e in grp) / len(grp))
        my = sum(e[2] for e in grp) / len(grp)
        merr = max(e[3] for e in grp)
        cfgs = tuple(e[0] for e in grp)
        label_txt = ", ".join(tags).replace(", T=8\n", ",\nT=8 ")
        merged.append((cfgs, mx, my, merr, label_txt))
    return merged


COST_OFFSETS = {
    # Cora: training time per epoch
    ("cora", "train_time_per_epoch", ("mlp",)): (6, -2, "left", "top", False),
    ("cora", "train_time_per_epoch", ("gcn-2",)): (
        0, 3, "center", "bottom", True
    ),
    ("cora", "train_time_per_epoch", ("gcn-4",)): (
        -3, -2, "right", "top", True
    ),
    ("cora", "train_time_per_epoch", ("gcn-8",)): (
        0, -3, "center", "top", True
    ),
    ("cora", "train_time_per_epoch", ("gcn-16",)): (
        5, 0, "left", "center", False
    ),
    ("cora", "train_time_per_epoch", ("kuramoto-4",)): (
        -3, 3, "right", "bottom", True
    ),
    ("cora", "train_time_per_epoch", ("kuramoto-8",)): (
        2, 3, "left", "bottom", True
    ),
    ("cora", "train_time_per_epoch", ("kuramoto-16", "kuramoto-8-s0.5")): (
        0, -4, "center", "top", True
    ),
    ("cora", "train_time_per_epoch", ("kuramoto-32",)): (
        0, 3, "center", "bottom", True
    ),
    ("cora", "train_time_per_epoch", ("kuramoto-32-s0.5",)): (
        0, -3, "center", "top", True
    ),
    # Cora: peak training memory
    ("cora", "train_peak_abs_mib", ("mlp",)): (6, -2, "left", "top", False),
    ("cora", "train_peak_abs_mib", ("gcn-2",)): (
        3, 3, "left", "bottom", True
    ),
    ("cora", "train_peak_abs_mib", ("gcn-4",)): (
        7, 1, "left", "bottom", False
    ),
    ("cora", "train_peak_abs_mib", ("gcn-8",)): (
        7, -1, "left", "top", False
    ),
    ("cora", "train_peak_abs_mib", ("gcn-16",)): (
        5, 0, "left", "center", False
    ),
    ("cora", "train_peak_abs_mib", ("kuramoto-4",)): (
        0, -3, "center", "top", True
    ),
    ("cora", "train_peak_abs_mib", ("kuramoto-8",)): (
        0, 3, "center", "bottom", True
    ),
    ("cora", "train_peak_abs_mib", ("kuramoto-16", "kuramoto-8-s0.5")): (
        0, -3, "center", "top", True
    ),
    ("cora", "train_peak_abs_mib", ("kuramoto-32",)): (
        0, 3, "center", "bottom", True
    ),
    ("cora", "train_peak_abs_mib", ("kuramoto-32-s0.5",)): (
        0, -3, "center", "top", True
    ),
    # Actor: training time per epoch & peak training memory
    ("actor", "train_time_per_epoch", ("mlp",)): (
        5, 2, "left", "bottom", False
    ),
    ("actor", "train_time_per_epoch", ("gcn-2",)): (
        4, 2, "left", "bottom", False
    ),
    ("actor", "train_time_per_epoch", ("gcn-4",)): (
        4, 2, "left", "bottom", False
    ),
    ("actor", "train_time_per_epoch", ("gcn-8",)): (
        0, -3, "center", "top", True
    ),
    ("actor", "train_time_per_epoch", ("gcn-16",)): (
        4, 0, "left", "center", False
    ),
    ("actor", "train_time_per_epoch", ("kuramoto-4",)): (
        0, -3, "center", "top", True
    ),
    ("actor", "train_time_per_epoch", ("kuramoto-8",)): (
        0, 3, "center", "bottom", True
    ),
    ("actor", "train_time_per_epoch", ("kuramoto-16", "kuramoto-8-s0.5")): (
        0, -3, "center", "top", True
    ),
    ("actor", "train_time_per_epoch", ("kuramoto-32",)): (
        0, 3, "center", "bottom", True
    ),
    ("actor", "train_time_per_epoch", ("kuramoto-32-s0.5",)): (
        0, -3, "center", "top", True
    ),
    ("actor", "train_peak_abs_mib", ("mlp",)): (
        5, 2, "left", "bottom", False
    ),
    ("actor", "train_peak_abs_mib", ("gcn-2",)): (
        4, 2, "left", "bottom", False
    ),
    ("actor", "train_peak_abs_mib", ("gcn-4",)): (
        4, 2, "left", "bottom", False
    ),
    ("actor", "train_peak_abs_mib", ("gcn-8",)): (
        0, -3, "center", "top", True
    ),
    ("actor", "train_peak_abs_mib", ("gcn-16",)): (
        4, 0, "left", "center", False
    ),
    ("actor", "train_peak_abs_mib", ("kuramoto-4",)): (
        0, -3, "center", "top", True
    ),
    ("actor", "train_peak_abs_mib", ("kuramoto-8",)): (
        0, 3, "center", "bottom", True
    ),
    ("actor", "train_peak_abs_mib", ("kuramoto-16", "kuramoto-8-s0.5")): (
        0, -3, "center", "top", True
    ),
    ("actor", "train_peak_abs_mib", ("kuramoto-32",)): (
        0, 3, "center", "bottom", True
    ),
    ("actor", "train_peak_abs_mib", ("kuramoto-32-s0.5",)): (
        0, -3, "center", "top", True
    ),
}


def _annotate_cost_panel(ax, ds, c_key, entries):
    """Place non-overlapping labels on a cost panel, merging cost ties."""
    merged = _merge_cost_points(entries)
    for cfgs, x_val, y_val, err_val, label_txt in merged:
        dx, dy, ha, va, use_err = COST_OFFSETS.get(
            (ds, c_key, cfgs), (4, 2, "left", "bottom", False)
        )
        _annotate_point(
            ax,
            x_val,
            y_val,
            err_val if use_err else 0.0,
            label_txt,
            dx,
            dy,
            ha,
            va,
            7.0,
        )


def _make_cost_figure(plt, agg, homophily, cost_map, datasets, outdir):
    """Write study_cost.png (2x2 accuracy vs time and peak memory)."""
    cost_specs = [
        ("train_time_per_epoch", "Training time per epoch (ms)", 1000.0),
        ("train_peak_abs_mib", "Total peak training memory (MiB)", 1.0),
    ]
    gcn_color, gcn_marker, gcn_label = SERIES["gcn"]
    kura_color = SERIES["kuramoto"][0]
    style_map = {
        "mlp": (TEXT_SECONDARY, "P", "MLP (no propagation)", True),
        "gcn": (gcn_color, gcn_marker, gcn_label, True),
        "kuramoto": (kura_color, "o", "KuramotoGNN (K = 1)", True),
        "kuramoto_s05": (kura_color, "D", "KuramotoGNN, step 0.5", False),
    }

    fig, axes = plt.subplots(
        len(cost_specs),
        len(datasets),
        figsize=(FIG_WIDTH_IN, 4.9),
        dpi=FIG_DPI,
        squeeze=False,
    )
    pareto_sets = {}
    for row, (c_key, x_label, x_scale) in enumerate(cost_specs):
        for col, ds in enumerate(datasets):
            ax = axes[row, col]
            pts = []
            entries = []
            for cfg, m_dict in agg[ds].items():
                if cfg.startswith("k0-"):
                    continue
                crec = cost_map.get((ds, cfg))
                if crec is None or crec.get(c_key) is None:
                    continue
                x_val = float(crec[c_key]) * x_scale
                y_mean, y_std = m_dict["test_acc"]
                if not (math.isfinite(x_val) and math.isfinite(y_mean)):
                    continue
                y_pp = y_mean * 100.0
                e_pp = y_std * 100.0
                if cfg == "mlp":
                    fam = "mlp"
                elif cfg.startswith("gcn-"):
                    fam = "gcn"
                elif cfg.endswith("-s0.5"):
                    fam = "kuramoto_s05"
                else:
                    fam = "kuramoto"
                color, marker, label, filled = style_map[fam]
                mfc = color if filled else "none"
                mec = "white" if filled else color
                mew = 0.8 if filled else 1.15
                zord = 4 if fam == "kuramoto_s05" else 3
                ax.errorbar(
                    [x_val],
                    [y_pp],
                    yerr=[e_pp],
                    color=color,
                    marker=marker,
                    linestyle="none",
                    markerfacecolor=mfc,
                    markeredgecolor=mec,
                    markeredgewidth=mew,
                    capsize=2.5,
                    label=label,
                    zorder=zord,
                )
                entries.append((cfg, x_val, y_pp, e_pp, _cost_tag(cfg)))
                pts.append((x_val, y_pp, cfg))

            front = _pareto_front([(x, y) for x, y, _ in pts])
            front_xy = set(front)
            pareto_sets[(ds, c_key)] = {
                cfg for x, y, cfg in pts if (x, y) in front_xy
            }
            if front:
                ax.plot(
                    [p[0] for p in front],
                    [p[1] for p in front],
                    color=TEXT,
                    linestyle="--",
                    linewidth=1.1,
                    marker="o",
                    markersize=8.5,
                    markerfacecolor="none",
                    markeredgecolor=TEXT,
                    markeredgewidth=1.0,
                    label="Pareto front",
                    zorder=2.5,
                )
            ax.margins(x=0.16, y=0.20)
            _format_log10_xaxis(ax)
            _annotate_cost_panel(ax, ds, c_key, entries)
            ax.set_xlabel(x_label)
            if col == 0:
                ax.set_ylabel("Test accuracy (%)")
            if row == 0:
                ax.set_title(_dataset_title(ds, homophily))

    handles, labels = [], []
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
    handles, labels = _legend_order(handles, labels)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    _check_figure_overlaps(fig, "study_cost.png")
    path = osp.join(outdir, "study_cost.png")
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path, pareto_sets


def _config_order_key(cfg):
    """Canonical display sort key for configurations in printed tables."""
    ordered = (
        ["mlp"]
        + [f"gcn-{d}" for d in (2, 4, 8, 16)]
        + [
            "kuramoto-4",
            "kuramoto-8",
            "kuramoto-8-s0.5",
            "kuramoto-16",
            "kuramoto-32",
            "kuramoto-32-s0.5",
        ]
        + [f"k0-{t}" for t in (4, 8, 16, 32)]
    )
    if cfg in ordered:
        return (0, ordered.index(cfg), cfg)
    return (1, 0, cfg)


def _print_markdown_tables(agg, cost_map, datasets, pareto_sets):
    """Print one Markdown table per figure with all plotted values."""
    print("## Figure 1: study_accuracy.png")
    print("")
    print("| dataset | config | prop | test_acc_mean (%) | test_acc_std (%) |")
    print("|---|---|---:|---:|---:|")
    for ds in datasets:
        for cfg in sorted(agg[ds], key=_config_order_key):
            ent = agg[ds][cfg]
            m, s = ent["test_acc"]
            print(
                f"| {ds} | {cfg} | {ent['prop']} | "
                f"{100.0 * m:.2f} | {100.0 * s:.2f} |"
            )

    print("")
    print("## Figure 2: study_representation.png")
    print("")
    print(
        "| dataset | config | prop | S (mean ± std) | "
        "R (mean ± std; min-max) | J (mean ± std) |"
    )
    print("|---|---|---:|---:|---:|---:|")
    for ds in datasets:
        for cfg in sorted(agg[ds], key=_config_order_key):
            ent = agg[ds][cfg]
            sm, ss = ent["S"]
            rm, rs = ent["R"]
            rmin, rmax = ent["R_minmax"]
            jm, js = ent["J"]
            print(
                f"| {ds} | {cfg} | {ent['prop']} | "
                f"{sm:.3f} ± {ss:.3f} | "
                f"{rm:.3f} ± {rs:.3f} [{rmin:.3f}, {rmax:.3f}] | "
                f"{jm:.3f} ± {js:.3f} |"
            )

    print("")
    print("## Figure 3: study_cost.png")
    print("")
    print(
        "| dataset | config | train_time_ms | train_peak_abs_mib | "
        "test_acc (%) | pareto_time | pareto_mem |"
    )
    print("|---|---|---:|---:|---:|---|---|")
    p_time = pareto_sets
    for ds in datasets:
        for cfg in sorted(agg[ds], key=_config_order_key):
            if cfg.startswith("k0-"):
                continue
            crec = cost_map.get((ds, cfg), {})
            tr_ms = 1000.0 * float(crec["train_time_per_epoch"])
            mem = float(crec["train_peak_abs_mib"])
            m, s = agg[ds][cfg]["test_acc"]
            pt = "yes" if cfg in p_time[(ds, "train_time_per_epoch")] else "no"
            pm = "yes" if cfg in p_time[(ds, "train_peak_abs_mib")] else "no"
            print(
                f"| {ds} | {cfg} | {tr_ms:.2f} | {mem:.1f} | "
                f"{100.0 * m:.2f} ± {100.0 * s:.2f} | {pt} | {pm} |"
            )


def build_parser():
    """Build argument parser for blog figure generation."""
    parser = argparse.ArgumentParser(
        description="Generate blog figures for the KuramotoGNN study."
    )
    parser.add_argument("--final", nargs="+", required=True)
    parser.add_argument("--cost", nargs="+", required=True)
    parser.add_argument("--outdir", required=True)
    return parser


def main():
    """CLI entry point."""
    args = build_parser().parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    raw_final = dedupe_runs(load_jsonl(args.final))
    agg, homophily = _aggregate_runs(raw_final)
    datasets = sorted(agg, key=_dataset_sort_key)
    if not datasets:
        raise ValueError("No successful final records found.")

    cost_recs = load_jsonl(args.cost)
    cost_map = {
        (r["dataset"], config_name(r)): r
        for r in cost_recs
        if r.get("status") == "ok"
    }

    plt = setup()
    p1 = _make_accuracy_figure(plt, agg, homophily, datasets, args.outdir)
    p2 = _make_representation_figure(
        plt, agg, homophily, datasets, args.outdir
    )
    p3, pareto_sets = _make_cost_figure(
        plt, agg, homophily, cost_map, datasets, args.outdir
    )
    _print_markdown_tables(agg, cost_map, datasets, pareto_sets)
    print(f"\nWrote: {p1}, {p2}, {p3}")


if __name__ == "__main__":
    main()
