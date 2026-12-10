"""Draw blog Figure 3 (implementation_overview.png): data flow through KuramotoGNN.

Three rows (input stage, the KuramotoConv solver loop, output stage) at
7.0 x 4.68 in and 200 dpi, checked against ``kuramoto_gnn.py`` and
``kuramoto_conv.py``, in the shared three-diagram color language:
- Own drive / natural frequency (Omega): blue #257de0
- Neighbor interaction / attention (a_ij, K sum a_ij sin(x_j - x_i)): violet #6a4ce2
- Resulting velocity and state: ink #191919
- Neutral structure (boxes, arrows): grays #8a8a8a / #d0d0d0
"""
import os

import viz_style as vs

plt = vs.setup()
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["mathtext.default"] = "regular"

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT_DIR = "."  # set from --out
BG = vs.BG
TEXT = vs.TEXT
TEXT_SECONDARY = vs.TEXT_SECONDARY

# Unified three-diagram color language
DRIVE_BLUE = "#257de0"
DRIVE_TINT = "#eef5fe"
INTERACT_VIOLET = "#6a4ce2"
INTERACT_TINT = "#f3f0fd"
STATE_INK = "#191919"
STATE_TINT = "#f4f4f4"
NEUTRAL_FILL = "#fafafa"
INSET_BG = "#fbfbfb"
GRAY_DARK = "#8a8a8a"
GRAY_LIGHT = "#d0d0d0"


def _draw_box(
    ax, x0, y0, w, h,
    facecolor=BG, edgecolor=GRAY_LIGHT, lw=1.15, radius=0.14, zorder=3,
):
    """Draw a rounded rectangle from bottom-left (x0, y0) with size (w, h)."""
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_arrow(ax, p0, p1, color=GRAY_DARK, lw=1.35, scale=11, zorder=4):
    """Draw a straight arrow from p0 to p1."""
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=scale,
        color=color,
        linewidth=lw,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


TITLE_PT = 11.0   # box titles (was 9.2-9.5 pt in the single-row layout)
SUB_PT = 10.0     # box subtitles and edge labels (was 9.0 pt)


def _box_text(ax, x0, y0, w, h, title, subs=(), title_color=TEXT, bold=False,
              title_first=True):
    """Center a title and up to two subtitle lines in a box."""
    cx = x0 + 0.5 * w
    if not subs:
        ax.text(cx, y0 + 0.5 * h, title, ha="center", va="center",
                fontsize=TITLE_PT, fontweight="bold" if bold else "medium",
                color=title_color, zorder=5)
        return
    if len(subs) == 1 and title_first:
        ax.text(cx, y0 + 0.5 * h + 0.21, title, ha="center", va="center",
                fontsize=TITLE_PT, fontweight="bold" if bold else "medium",
                color=title_color, zorder=5)
        ax.text(cx, y0 + 0.5 * h - 0.23, subs[0], ha="center", va="center",
                fontsize=SUB_PT, color=TEXT_SECONDARY, zorder=5)
    elif len(subs) == 1:
        # Secondary line on top, main state below (e.g. "current phases" / X(t)).
        ax.text(cx, y0 + 0.5 * h + 0.22, subs[0], ha="center", va="center",
                fontsize=SUB_PT, color=TEXT_SECONDARY, zorder=5)
        ax.text(cx, y0 + 0.5 * h - 0.21, title, ha="center", va="center",
                fontsize=TITLE_PT, fontweight="medium", color=title_color, zorder=5)
    else:
        ax.text(cx, y0 + h - 0.33, title, ha="center", va="center",
                fontsize=TITLE_PT, fontweight="medium", color=title_color, zorder=5)
        ax.text(cx, y0 + 0.43, "\n".join(subs), ha="center", va="center",
                fontsize=SUB_PT, color=TEXT_SECONDARY, linespacing=1.15, zorder=5)


def _polyline_arrow(ax, pts, color, lw=1.35, scale=10.5, zorder=5):
    """Draw an elbow path through pts with an arrowhead on the last segment."""
    xs, ys = zip(*pts[:-1])
    ax.plot(list(xs) + [pts[-2][0]], list(ys) + [pts[-2][1]], color=color,
            linewidth=lw, solid_joinstyle="round", solid_capstyle="butt", zorder=zorder)
    _draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, scale=scale, zorder=zorder)


def make_implementation_overview():
    """Create implementation_overview.png (7.0 x 4.68 in at 200 dpi).

    Three rows so that the labels stay legible at article width: the model's
    input stage (features -> encoder -> X(0)), KuramotoConv drawn as a panel
    with its solver loop wrapped into a clockwise cycle, and the output stage
    (X(T) -> decoder -> class scores). X(0) feeds attention, the frequencies,
    and the solver's initial state X(t = 0).
    """
    # Coordinate grid: 2.0 data units = 1.0 inch (x 0..14.0, y 0..9.35)
    fig_w, fig_h = vs.FIG_WIDTH_IN, 4.675
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=vs.FIG_DPI)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(0.0, 2.0 * fig_w)
    ax.set_ylim(0.0, 2.0 * fig_h)

    # Outer columns (input and output rows) and inner loop columns.
    col_a, col_b, col_c = (0.40, 3.70), (5.15, 3.70), (9.90, 3.70)
    loop_l, loop_m, loop_r = (0.95, 2.60), (4.35, 4.30), (9.45, 3.80)

    # ------------------------------------------------------------------
    # 1. Input row: Node features X -> Encoder -> Initial phases X(0)
    # ------------------------------------------------------------------
    y_top, h_top = 8.10, 1.15
    top = [
        (col_a, "Node features X", ["[N × F]"], STATE_TINT, GRAY_LIGHT, 1.15),
        (col_b, "Encoder", ["input dropout, linear"], BG, GRAY_DARK, 1.15),
        (col_c, "Initial phases X(0)", ["[N × C]"], STATE_TINT, GRAY_DARK, 1.25),
    ]
    for (x0, w), title, subs, fc, ec, lw in top:
        _draw_box(ax, x0, y_top, w, h_top, facecolor=fc, edgecolor=ec, lw=lw, zorder=4)
        _box_text(ax, x0, y_top, w, h_top, title, subs)
    for (a, _, _, _, _, _), (b, _, _, _, _, _) in zip(top, top[1:]):
        _draw_arrow(ax, (a[0] + a[1] + 0.03, y_top + 0.5 * h_top),
                    (b[0] - 0.03, y_top + 0.5 * h_top), scale=10.5, zorder=5)

    # ------------------------------------------------------------------
    # 2. KuramotoConv panel
    # ------------------------------------------------------------------
    pan_x0, pan_y0, pan_x1, pan_y1 = 0.25, 1.90, 13.75, 7.30
    _draw_box(ax, pan_x0, pan_y0, pan_x1 - pan_x0, pan_y1 - pan_y0,
              facecolor=INSET_BG, edgecolor=STATE_INK, lw=1.45, radius=0.18, zorder=1.5)
    ax.text(pan_x1 - 0.30, 2.93, "KuramotoConv", ha="right", va="center",
            fontsize=TITLE_PT, fontweight="bold", color=TEXT, zorder=4)
    ax.text(pan_x1 - 0.30, 2.45, "ODE solver, t = 0 → T", ha="right", va="center",
            fontsize=SUB_PT, color=TEXT_SECONDARY, zorder=4)

    # Row b: graph input, attention, frequencies (all fixed before integration)
    y_b, h_b = 5.45, 1.30
    gx0, gw, gh = 1.05, 2.40, 0.98
    gy0 = y_b + 0.5 * (h_b - gh)
    _draw_box(ax, gx0, gy0, gw, gh, facecolor=STATE_TINT, edgecolor=GRAY_DARK,
              lw=1.1, radius=0.20, zorder=4)
    ax.text(gx0 + 0.5 * gw, gy0 + 0.5 * gh, "graph\n(edge_index)", ha="center",
            va="center", fontsize=SUB_PT, color=TEXT, linespacing=1.12, zorder=5)

    att_x0, att_w = loop_m
    _draw_box(ax, att_x0, y_b, att_w, h_b, facecolor=INTERACT_TINT,
              edgecolor=INTERACT_VIOLET, lw=1.35, zorder=4)
    _box_text(ax, att_x0, y_b, att_w, h_b, r"Attention $a_{ij}$",
              ["computed once from X(0)", "and the graph edges"])

    om_x0, om_w = loop_r
    _draw_box(ax, om_x0, y_b, om_w, h_b, facecolor=DRIVE_TINT,
              edgecolor=DRIVE_BLUE, lw=1.35, zorder=4)
    _box_text(ax, om_x0, y_b, om_w, h_b, r"Frequencies $\Omega$ = X(0)",
              ["fixed during integration"])

    _draw_arrow(ax, (gx0 + gw + 0.03, y_b + 0.5 * h_b),
                (att_x0 - 0.03, y_b + 0.5 * h_b), lw=1.25, scale=10.0, zorder=5)

    # Branches from X(0): violet to attention, blue to frequencies, and gray to
    # the solver's initial state X(t = 0).
    x0_bottom = y_top - 0.02
    _polyline_arrow(ax, [(10.90, x0_bottom), (10.90, 7.02), (7.60, 7.02),
                         (7.60, y_b + h_b + 0.03)], INTERACT_VIOLET)
    _polyline_arrow(ax, [(12.20, x0_bottom), (12.20, x0_bottom),
                         (12.20, y_b + h_b + 0.03)], DRIVE_BLUE)

    # Row c: current phases X(t) -> neighbor interactions -> velocity
    y_c, h_c = 3.70, 1.10
    yc_c = y_c + 0.5 * h_c
    xt_x0, xt_w = loop_l
    _draw_box(ax, xt_x0, y_c, xt_w, h_c, facecolor=BG, edgecolor=GRAY_DARK, lw=1.2, zorder=4)
    _box_text(ax, xt_x0, y_c, xt_w, h_c, "X(t)", ["current phases"], title_first=False)
    _draw_box(ax, att_x0, y_c, att_w, h_c, facecolor=INTERACT_TINT,
              edgecolor=INTERACT_VIOLET, lw=1.35, zorder=4)
    ax.text(att_x0 + 0.5 * att_w, yc_c + 0.22, "neighbor interactions", ha="center",
            va="center", fontsize=SUB_PT, color=TEXT, zorder=5)
    ax.text(att_x0 + 0.5 * att_w, yc_c - 0.21, r"$K\,\Sigma_j\, a_{ij}\,\sin(x_j - x_i)$",
            ha="center", va="center", fontsize=TITLE_PT, color=TEXT, zorder=5)
    _draw_box(ax, om_x0, y_c, om_w, h_c, facecolor=STATE_TINT, edgecolor=STATE_INK,
              lw=1.35, zorder=4)
    ax.text(om_x0 + 0.5 * om_w, yc_c + 0.22, "velocity =", ha="center", va="center",
            fontsize=SUB_PT, color=TEXT, zorder=5)
    ax.text(om_x0 + 0.5 * om_w, yc_c - 0.21, r"$\Omega$ + interactions", ha="center",
            va="center", fontsize=TITLE_PT, fontweight="medium", color=TEXT, zorder=5)
    _draw_arrow(ax, (xt_x0 + xt_w + 0.03, yc_c), (att_x0 - 0.03, yc_c), zorder=5)
    _draw_arrow(ax, (att_x0 + att_w + 0.03, yc_c), (om_x0 - 0.03, yc_c), zorder=5)

    # Fixed inputs feeding the loop
    x_feed_att = att_x0 + 0.5 * att_w
    _draw_arrow(ax, (x_feed_att, y_b - 0.02), (x_feed_att, y_c + h_c + 0.03),
                color=INTERACT_VIOLET, lw=1.4, zorder=5)
    ax.text(x_feed_att + 0.14, 0.5 * (y_b + y_c + h_c), r"$a_{ij}$", ha="left",
            va="center", fontsize=SUB_PT, color=TEXT, zorder=5)
    x_feed_om = om_x0 + 0.5 * om_w
    _draw_arrow(ax, (x_feed_om, y_b - 0.02), (x_feed_om, y_c + h_c + 0.03),
                color=DRIVE_BLUE, lw=1.4, zorder=5)
    ax.text(x_feed_om + 0.14, 0.5 * (y_b + y_c + h_c), r"$\Omega$", ha="left",
            va="center", fontsize=SUB_PT, color=TEXT, zorder=5)

    # Initial state: X(0) -> X(t) at t = 0, routed above the panel and down its
    # left margin into X(t).
    y_j, x_margin = 7.60, 0.58
    _polyline_arrow(ax, [(10.25, x0_bottom), (10.25, y_j), (x_margin, y_j),
                         (x_margin, yc_c), (xt_x0 - 0.03, yc_c)], GRAY_DARK)
    # Label set on the line itself (a background pill hides the line behind it),
    # so it reads as belonging to this arrow and not to a box above.
    lbl_cx = 4.70
    _draw_box(ax, lbl_cx - 1.30, y_j - 0.21, 2.60, 0.42, facecolor=BG,
              edgecolor="none", lw=0.0, radius=0.08, zorder=5.5)
    ax.text(lbl_cx, y_j, "initial state (t = 0)", ha="center", va="center",
            fontsize=SUB_PT, color=TEXT_SECONDARY, zorder=6)

    # Row d: X(t + h) <- solver step <- velocity
    y_d, h_d = 2.20, 0.90
    yc_d = y_d + 0.5 * h_d
    ss_x0, ss_w = 5.10, 2.80
    _draw_box(ax, ss_x0, y_d, ss_w, h_d, facecolor=BG, edgecolor=GRAY_DARK, lw=1.2, zorder=4)
    _box_text(ax, ss_x0, y_d, ss_w, h_d, "solver step")
    _draw_box(ax, xt_x0, y_d, xt_w, h_d, facecolor=BG, edgecolor=GRAY_DARK, lw=1.2, zorder=4)
    _box_text(ax, xt_x0, y_d, xt_w, h_d, "X(t + h)")
    _polyline_arrow(ax, [(9.80, y_c - 0.02), (9.80, yc_d), (ss_x0 + ss_w + 0.03, yc_d)],
                    GRAY_DARK)
    _draw_arrow(ax, (ss_x0 - 0.03, yc_d), (xt_x0 + xt_w + 0.03, yc_d), zorder=5)

    # Loop back: X(t + h) becomes the next X(t)
    x_l = xt_x0 + 0.5 * xt_w
    _draw_arrow(ax, (x_l, y_d + h_d + 0.02), (x_l, y_c - 0.03), zorder=5)
    ax.text(x_l + 0.16, 0.5 * (y_d + h_d + y_c), "repeat until t = T", ha="left",
            va="center", fontsize=SUB_PT, color=TEXT_SECONDARY, zorder=5)

    # ------------------------------------------------------------------
    # 3. Output row: X(T) -> Decoder -> Class scores
    # ------------------------------------------------------------------
    y_bot, h_bot = 0.10, 1.30
    _draw_arrow(ax, (x_l, y_d - 0.02), (x_l, y_bot + h_bot + 0.03), zorder=5)
    ax.text(x_l + 0.16, 0.5 * (pan_y0 + y_bot + h_bot), "at t = T", ha="left",
            va="center", fontsize=SUB_PT, color=TEXT_SECONDARY, zorder=5)
    bottom = [
        (col_a, "Final phases X(T)", ["[N × C]"], STATE_TINT, GRAY_DARK, 1.25),
        (col_b, "Decoder", ["activation (ReLU),", "dropout, linear"], BG, GRAY_DARK, 1.15),
        (col_c, "Class scores", ["[N × classes]"], STATE_TINT, GRAY_LIGHT, 1.15),
    ]
    for (x0, w), title, subs, fc, ec, lw in bottom:
        _draw_box(ax, x0, y_bot, w, h_bot, facecolor=fc, edgecolor=ec, lw=lw, zorder=4)
        _box_text(ax, x0, y_bot, w, h_bot, title, subs)
    for (a, _, _, _, _, _), (b, _, _, _, _, _) in zip(bottom, bottom[1:]):
        _draw_arrow(ax, (a[0] + a[1] + 0.03, y_bot + 0.5 * h_bot),
                    (b[0] - 0.03, y_bot + 0.5 * h_bot), scale=10.5, zorder=5)

    out_path = os.path.join(OUT_DIR, "implementation_overview.png")
    fig.savefig(out_path, dpi=vs.FIG_DPI)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=os.environ.get("FIG_OUT", "."),
                        help="output directory (default: $FIG_OUT, else the current directory)")
    OUT_DIR = parser.parse_args().out
    os.makedirs(OUT_DIR, exist_ok=True)
    p = make_implementation_overview()
    print("Generated:", p)
