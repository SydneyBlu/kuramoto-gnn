"""Draw blog Figure 7 (velocity_dispersion.png): velocity dispersion on Cora."""
import os
import csv
import json
import os.path as osp

import viz_style as vs

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "results/sherlock_D/results")
OUT_DIR = "."  # set from --out

SERIES_SPECS = [
    ("learned", "learned frequencies", vs.SERIES["kuramoto"][0]),
    ("zero", "zero frequencies", vs.SERIES["kuramoto_omega0"][0]),
]

GRID_SPECS = [
    ("1", "synchronization/metrics.json", "-", 1.8),
    ("0.25", "synchronization_grid025/metrics.json", "--", 1.6),
]


def load_data():
    """Load step-1 and step-0.25 velocity dispersion JSON files and step-1 test accuracies."""
    datasets = {}
    test_accs = {}
    for grid_label, filename, _, _ in GRID_SPECS:
        path = osp.join(DATA_DIR, filename)
        with open(path) as f:
            raw = json.load(f)
        datasets[grid_label] = {}
        for key, _, _ in SERIES_SPECS:
            entry = raw[key]
            times = list(entry["velocity_time"])
            spreads = list(entry["velocity_spread"])
            assert len(times) == len(spreads) and len(times) > 0, (grid_label, key)
            datasets[grid_label][key] = (times, spreads)
            if grid_label == "1":
                test_accs[key] = float(entry["test"])
    return datasets, test_accs


def verify_values(datasets, test_accs):
    """Assert final step-1 spreads (0.698, 0.085) and test accuracies (0.811, 0.787)."""
    learned_end = datasets["1"]["learned"][1][-1]
    zero_end = datasets["1"]["zero"][1][-1]
    assert round(learned_end, 3) == 0.698, f"Expected 0.698, got {learned_end}"
    assert round(zero_end, 3) == 0.085, f"Expected 0.085, got {zero_end}"
    assert round(test_accs["learned"], 3) == 0.811, f"Expected 0.811, got {test_accs['learned']}"
    assert round(test_accs["zero"], 3) == 0.787, f"Expected 0.787, got {test_accs['zero']}"
    return learned_end, zero_end


def write_values_csv(datasets, out_path):
    """Write exact plotted values to CSV."""
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "grid_step", "velocity_time", "velocity_spread"])
        for grid_label, _, _, _ in GRID_SPECS:
            for key, _, _ in SERIES_SPECS:
                times, spreads = datasets[grid_label][key]
                for t, s in zip(times, spreads):
                    writer.writerow([key, grid_label, repr(t), repr(s)])


def draw():
    """Render velocity_dispersion.png and verify final values."""
    datasets, test_accs = load_data()
    learned_end, zero_end = verify_values(datasets, test_accs)
    csv_path = osp.join(OUT_DIR, "values_velocity_dispersion.csv")
    write_values_csv(datasets, csv_path)

    plt = vs.setup()
    fig, ax = plt.subplots(
        figsize=(vs.FIG_WIDTH_IN, 3.25),
        dpi=vs.FIG_DPI,
    )
    fig.subplots_adjust(left=0.095, right=0.980, bottom=0.155, top=0.965)

    for key, label, color in SERIES_SPECS:
        for grid_label, _, ls, lw in GRID_SPECS:
            times, spreads = datasets[grid_label][key]
            zord = 3.4 if (key == "learned" and grid_label == "1") else (
                3.2 if grid_label == "1" else 3.0
            )
            ax.plot(
                times, spreads,
                linestyle=ls,
                linewidth=lw,
                color=color,
                zorder=zord,
            )

        # Direct label at the right end of the curves; align final value to step-1 end
        step1_t, step1_s = datasets["1"][key]
        step025_t, _ = datasets["0.25"][key]
        end_x = max(step1_t[-1], step025_t[-1])
        end_y = step1_s[-1]
        dy_pt = -3.5 if key == "learned" else 2.5
        ax.annotate(
            f"{label} \u00b7 {100.0 * test_accs[key]:.1f}% test\n{end_y:.3f}",
            xy=(end_x, end_y),
            xytext=(7, dy_pt),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=vs.FONT_SIZE_ANNOTATION,
            fontweight="medium",
            color=color,
            linespacing=1.22,
        )

    # Corner notes in secondary gray (run details + line-style key) and zero-baseline note
    ax.text(
        0.99, 0.915,
        "Cora \u00b7 seed 0 \u00b7 trained T = 16, K = 1 \u00b7 all channels",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=vs.FONT_SIZE_ANNOTATION,
        color=vs.TEXT_SECONDARY,
    )
    ax.text(
        0.99, 0.840,
        "Solid: grid step 1 \u00b7 Dashed: grid step 0.25",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=vs.FONT_SIZE_ANNOTATION,
        color=vs.TEXT_SECONDARY,
    )
    # Direct label for the dashed curves: the same trained weights, re-integrated
    # on the finer grid (both runs: seed 0, identical test accuracy and best epoch).
    import numpy as np
    lbl_x, lbl_y = 6.9, 0.50
    # One leader, to the learned-frequency dashed curve, which lies below its solid
    # curve (a leader to the lower dashed curve would cross the solid one).
    for key, t_pt, dy in (("learned", 8.6, 0.055),):
        times, spreads = datasets["0.25"][key]
        y_pt = float(np.interp(t_pt, times, spreads))
        ax.annotate(
            "",
            xy=(t_pt, y_pt + (-0.012 if dy > 0 else 0.012)),
            xytext=(lbl_x + (0.9 if dy > 0 else -0.9), lbl_y + dy),
            arrowprops=dict(arrowstyle="-", color=vs.AXIS, lw=0.8, shrinkA=0, shrinkB=0),
        )
    ax.text(
        lbl_x, lbl_y,
        "dashed: finer grid (0.25), same weights",
        ha="center",
        va="center",
        fontsize=vs.FONT_SIZE_ANNOTATION,
        color=vs.TEXT_SECONDARY,
    )
    zero_end_x = max(datasets["1"]["zero"][0][-1], datasets["0.25"]["zero"][0][-1])
    ax.annotate(
        "\u2192 0 would mean frequency locking",
        xy=(zero_end_x, 0.0),
        xytext=(7, 1.5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=vs.FONT_SIZE_ANNOTATION - 0.5,
        color=vs.TEXT_SECONDARY,
    )

    ax.set_xlim(-0.3, 22.8)
    ax.set_ylim(-0.04, 1.07)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Integration time t")
    ax.set_ylabel("Spread of node velocities (relative to start)")

    out_path = osp.join(OUT_DIR, "velocity_dispersion.png")
    fig.savefig(out_path, dpi=vs.FIG_DPI)
    plt.close(fig)

    print(f"wrote {out_path}")
    print(f"wrote {csv_path}")
    print(
        f"ASSERT PASS: learned final spread = {learned_end:.6f} (round 3: {round(learned_end, 3):.3f}), "
        f"zero final spread = {zero_end:.6f} (round 3: {round(zero_end, 3):.3f})"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.environ.get("FIG_OUT", "."),
                        help="output directory (default: $FIG_OUT, else the current directory)")
    OUT_DIR = parser.parse_args().out
    os.makedirs(OUT_DIR, exist_ok=True)
    draw()
