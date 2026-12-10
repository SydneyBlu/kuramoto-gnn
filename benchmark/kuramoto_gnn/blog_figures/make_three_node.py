"""Draw blog Figure 2 (three_node_example.png): one evaluation of Equation (2) at a node.

Produces ``three_node_example.png`` at 7.0 in wide x 200 dpi,
using the unified three-diagram color language:
- Own drive / natural frequency (omega_i, Omega): blue #257de0
- Neighbor interaction / attention: violet #6a4ce2
- Resulting velocity and state: ink #191919
- Neutral structure (boxes, arrows): grays #8a8a8a / #d0d0d0
"""
import os
import numpy as np

import viz_style as vs

plt = vs.setup()
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["mathtext.default"] = "regular"

from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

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
STATE_TINT = "#f5f5f5"
GRAY_DARK = "#8a8a8a"
GRAY_LIGHT = "#d0d0d0"

# ---------------------------------------------------------------------------
# Exact derivation of the illustrative three-node example (Equation 2, K = 1)
# ---------------------------------------------------------------------------
# Equation (2) in the post:
#     dx_i / dt = omega_i + K * sum_j a_ij * sin(x_j - x_i)
#
# Prescribed setup (one channel, K = 1, Omega = X(0), no self-loops):
#   Node phases:      x_A = 0,  x_B = pi / 2,  x_C = 2 * pi / 3
#   Incoming weights: a_BA = 1/2  (edge A -> B),  a_BC = 1/2  (edge C -> B)
#   B's frequency:    omega_B = x_B = pi / 2
#
# Messages into B:
#   A -> B: a_BA * sin(x_A - x_B) = (1/2) * sin(0 - pi/2)
#                                 = (1/2) * (-1) = -1/2 = -0.5
#   C -> B: a_BC * sin(x_C - x_B) = (1/2) * sin(2*pi/3 - pi/2)
#                                 = (1/2) * sin(pi/6)
#                                 = (1/2) * (1/2) = +1/4 = +0.25
#
# Net neighbor interaction at B:
#   K * (msg_AB + msg_CB) = 1 * (-1/2 + 1/4) = -1/4 = -0.25
#
# B's update:
#   dx_B / dt = omega_B + net_interaction
#             = pi/2 - 1/4 = 1.5707963267948966 - 0.25 = 1.3207963267948966 ≈ 1.321
X_A = 0.0
X_B = np.pi / 2.0
X_C = 2.0 * np.pi / 3.0
K = 1.0
W_AB = 0.5
W_CB = 0.5
OMEGA_B = X_B

MSG_AB = W_AB * np.sin(X_A - X_B)
MSG_CB = W_CB * np.sin(X_C - X_B)
NET_B = K * (MSG_AB + MSG_CB)
DX_B_DT = OMEGA_B + NET_B

assert np.isclose(MSG_AB, -0.5, atol=1e-12), f"Expected -0.5, got {MSG_AB}"
assert np.isclose(MSG_CB, 0.25, atol=1e-12), f"Expected +0.25, got {MSG_CB}"
assert np.isclose(NET_B, -0.25, atol=1e-12), f"Expected -0.25, got {NET_B}"
assert np.isclose(DX_B_DT, np.pi / 2.0 - 0.25, atol=1e-12), f"Unexpected dx_B/dt: {DX_B_DT}"
assert round(DX_B_DT, 3) == 1.321, f"Expected 1.321 rounded, got {DX_B_DT:.6f}"


def _draw_clock_glyph(ax, cx, cy, radius, angle_rad, hand_color, is_primary=False):
    """Draw a tiny unit-circle glyph with a radial hand at ``angle_rad``."""
    ax.add_patch(
        Circle((cx, cy), radius, fill=False, edgecolor=GRAY_LIGHT, linewidth=1.0, zorder=2)
    )
    # Faint 0-radian reference tick on the right rim
    ax.plot(
        [cx + radius * 0.76, cx + radius],
        [cy, cy],
        color=GRAY_LIGHT,
        linewidth=0.8,
        zorder=2,
    )
    hx = cx + radius * 0.88 * np.cos(angle_rad)
    hy = cy + radius * 0.88 * np.sin(angle_rad)
    ax.plot(
        [cx, hx], [cy, hy],
        color=hand_color,
        linewidth=1.7 if is_primary else 1.45,
        solid_capstyle="round",
        zorder=4,
    )
    ax.scatter([cx], [cy], s=7, color=hand_color, zorder=5)
    ax.scatter(
        [cx + radius * np.cos(angle_rad)],
        [cy + radius * np.sin(angle_rad)],
        s=15,
        color=hand_color,
        edgecolors=BG,
        linewidths=0.5,
        zorder=6,
    )


def _draw_rounded_pill(ax, cx, cy, width, height, facecolor, edgecolor, lw=1.25, radius=0.09, zorder=3):
    """Draw a rounded rectangle centered at (cx, cy) in data coordinates."""
    patch = FancyBboxPatch(
        (cx - 0.5 * width, cy - 0.5 * height),
        width,
        height,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def make_three_node():
    """Create three_node_example.png (7.0 x 2.80 in at 200 dpi)."""
    fig = plt.figure(figsize=(vs.FIG_WIDTH_IN, 2.80), dpi=vs.FIG_DPI)
    fig.patch.set_facecolor(BG)

    ax = fig.add_axes([0.015, 0.04, 0.97, 0.93], frameon=False)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.85, 7.85)
    ax.set_ylim(-1.60, 1.54)

    y_node = 0.24
    r_node = 0.38
    x_positions = {"A": 0.0, "B": 3.5, "C": 7.0}

    # Incoming arrows in neutral structure gray
    arrow_style = dict(arrowstyle="-|>", mutation_scale=13, color=GRAY_DARK, lw=1.6, zorder=2)
    ax.add_patch(FancyArrowPatch((x_positions["A"] + r_node + 0.12, y_node),
                                 (x_positions["B"] - r_node - 0.12, y_node), **arrow_style))
    ax.add_patch(FancyArrowPatch((x_positions["C"] - r_node - 0.12, y_node),
                                 (x_positions["B"] + r_node + 0.12, y_node), **arrow_style))

    # Edge weights above arrows
    ax.text(1.75, y_node + 0.15, "weight \u00bd", ha="center", va="bottom", fontsize=9.2, color=TEXT_SECONDARY)
    ax.text(5.25, y_node + 0.15, "weight \u00bd", ha="center", va="bottom", fontsize=9.2, color=TEXT_SECONDARY)

    # Message values below arrows: arithmetic in ink, message value in violet-tinted pill
    # Left arrow (A -> B): 1/2 * sin(0 - pi/2) = [-1/2], centered on x = 1.75
    y_msg_1 = y_node - 0.31
    ax.text(
        1.99, y_msg_1,
        "\u00bd\u00b7sin(0 \u2212 \u03c0/2) =",
        ha="right", va="center", fontsize=9.3, color=TEXT,
    )
    _draw_rounded_pill(
        ax, cx=2.36, cy=y_msg_1, width=0.54, height=0.30,
        facecolor=INTERACT_TINT, edgecolor=INTERACT_VIOLET, lw=1.2, radius=0.08,
    )
    ax.text(
        2.36, y_msg_1,
        "\u2212\u00bd",
        ha="center", va="center", fontsize=9.4, fontweight="medium", color=TEXT, zorder=5,
    )

    # Right arrow (C -> B):
    #   1/2 * sin(2pi/3 - pi/2)
    #   = 1/2 * sin(pi/6) = [+1/4], centered on x = 5.25
    ax.text(
        5.25, y_node - 0.17,
        "\u00bd\u00b7sin(2\u03c0/3 \u2212 \u03c0/2)",
        ha="center", va="top", fontsize=9.3, color=TEXT,
    )
    y_msg_2 = y_node - 0.56
    ax.text(
        5.36, y_msg_2,
        "= \u00bd\u00b7sin(\u03c0/6) =",
        ha="right", va="center", fontsize=9.3, color=TEXT,
    )
    _draw_rounded_pill(
        ax, cx=5.73, cy=y_msg_2, width=0.54, height=0.30,
        facecolor=INTERACT_TINT, edgecolor=INTERACT_VIOLET, lw=1.2, radius=0.08,
    )
    ax.text(
        5.73, y_msg_2,
        "+\u00bc",
        ha="center", va="center", fontsize=9.4, fontweight="medium", color=TEXT, zorder=5,
    )

    # Nodes and phase clock-hand glyphs (state = ink, structure = neutral gray)
    nodes = [
        ("A", X_A, "0", False),
        ("B", X_B, "\u03c0/2", True),
        ("C", X_C, "2\u03c0/3", False),
    ]
    for name, angle_rad, phase_str, is_b in nodes:
        xn = x_positions[name]
        if is_b:
            ax.add_patch(Circle((xn, y_node), r_node, facecolor=STATE_TINT, edgecolor=STATE_INK, lw=1.75, zorder=4))
            ax.text(xn, y_node, name, ha="center", va="center", fontsize=12.5, fontweight="bold", color=STATE_INK, zorder=5)
            hand_color = STATE_INK
        else:
            ax.add_patch(Circle((xn, y_node), r_node, facecolor=BG, edgecolor=GRAY_DARK, lw=1.4, zorder=4))
            ax.text(xn, y_node, name, ha="center", va="center", fontsize=12.5, fontweight="medium", color=TEXT, zorder=5)
            hand_color = TEXT_SECONDARY

        y_clk = y_node + r_node + 0.33
        _draw_clock_glyph(ax, xn, y_clk, radius=0.18, angle_rad=angle_rad, hand_color=hand_color, is_primary=is_b)
        ax.text(
            xn, y_clk + 0.26,
            f"phase = {phase_str}",
            ha="center", va="bottom", fontsize=9.5,
            color=TEXT if is_b else TEXT_SECONDARY,
        )

    # -----------------------------------------------------------------------
    # Three-term equation strip under B:
    #   [own drive +pi/2] + [neighbor interaction -1/4] = [velocity dx_B/dt ≈ 1.321]
    # -----------------------------------------------------------------------
    y_box = -0.94
    box_h = 0.38
    y_lbl = y_box - 0.5 * box_h - 0.10

    # Layout horizontally centered around B (x = 3.5)
    w1, w2, w3 = 1.16, 1.38, 1.84
    gap_op = 0.38  # space between boxes for '+' and '='
    total_w = w1 + gap_op + w2 + gap_op + w3
    x_left = x_positions["B"] - 0.5 * total_w

    cx1 = x_left + 0.5 * w1
    x_plus = x_left + w1 + 0.5 * gap_op
    cx2 = x_left + w1 + gap_op + 0.5 * w2
    x_eq = x_left + w1 + gap_op + w2 + 0.5 * gap_op
    cx3 = x_left + w1 + gap_op + w2 + gap_op + 0.5 * w3

    # Term 1: own drive (+pi/2) in blue
    _draw_rounded_pill(
        ax, cx=cx1, cy=y_box, width=w1, height=box_h,
        facecolor=DRIVE_TINT, edgecolor=DRIVE_BLUE, lw=1.35, radius=0.10,
    )
    ax.text(cx1, y_box, "+\u03c0/2", ha="center", va="center", fontsize=10.0, fontweight="medium", color=TEXT, zorder=5)
    ax.text(cx1, y_lbl, r"own drive ($\omega_B$)", ha="center", va="top", fontsize=9.0, color=TEXT_SECONDARY)

    # '+' operator
    ax.text(x_plus, y_box, "+", ha="center", va="center", fontsize=10.5, color=TEXT)

    # Term 2: neighbor interaction (-1/4) in violet
    _draw_rounded_pill(
        ax, cx=cx2, cy=y_box, width=w2, height=box_h,
        facecolor=INTERACT_TINT, edgecolor=INTERACT_VIOLET, lw=1.35, radius=0.10,
    )
    ax.text(cx2, y_box, "\u2212\u00bc", ha="center", va="center", fontsize=10.0, fontweight="medium", color=TEXT, zorder=5)
    ax.text(cx2, y_lbl, "neighbor interaction", ha="center", va="top", fontsize=9.0, color=TEXT_SECONDARY)

    # '=' operator
    ax.text(x_eq, y_box, "=", ha="center", va="center", fontsize=10.5, color=TEXT)

    # Term 3: velocity (dx_B/dt ≈ 1.321) in ink
    _draw_rounded_pill(
        ax, cx=cx3, cy=y_box, width=w3, height=box_h,
        facecolor=STATE_TINT, edgecolor=STATE_INK, lw=1.35, radius=0.10,
    )
    ax.text(
        cx3, y_box,
        r"$dx_B/dt$" + " \u2248 1.321",
        ha="center", va="center", fontsize=10.0, fontweight="normal", color=TEXT, zorder=5,
    )
    ax.text(cx3, y_lbl, "velocity", ha="center", va="top", fontsize=9.0, color=TEXT_SECONDARY)

    # Small corner note
    fig.text(
        0.985, 0.025,
        "illustrative values, not trained",
        ha="right", va="bottom", fontsize=9.0, color=GRAY_DARK,
    )

    out_path = os.path.join(OUT_DIR, "three_node_example.png")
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
    p = make_three_node()
    print("Generated:", p)
