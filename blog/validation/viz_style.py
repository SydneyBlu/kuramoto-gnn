"""Shared visual style for KuramotoGNN blog figures and diagrams.

Implements the light-mode design tokens from ``viz/style/palette.md`` and
``viz/style/marks-and-anatomy.md`` at Medium column scale (7.0 in at 200 dpi).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FIG_WIDTH_IN = 7.0
FIG_DPI = 200

# Surface and ink tokens (light mode, palette.md)
BG = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Categorical palette in fixed slot order (palette.md, light mode)
PALETTE = [
    "#257de0",  # 1: blue
    "#f47230",  # 2: orange
    "#00b894",  # 3: aqua
    "#f2a600",  # 4: yellow
    "#ee7fac",  # 5: magenta
    "#008a17",  # 6: green
    "#6a4ce2",  # 7: violet
    "#ec4647",  # 8: red
]

# Sequential blue ramp (palette.md) for control variants of KuramotoGNN
BLUE_RAMP = {
    100: "#cce3fd",
    150: "#b6d5f8",
    200: "#9dc8f7",
    250: "#84b9f3",
    300: "#6aabf1",
    350: "#519ced",
    400: "#338ced",
    450: "#257de0",
    500: "#2370cd",
    550: "#1b64be",
    600: "#1757ac",
    650: "#0f4a96",
    700: "#0e3d7e",
}

# Fixed model encoding across all figures: (color, marker, linestyle, label)
SERIES = {
    "kuramoto": (PALETTE[0], "o", "-", "KuramotoGNN, learned frequencies"),
    "kuramoto_omega0": (BLUE_RAMP[300], "s", "--", "KuramotoGNN, zero frequencies"),
    "kuramoto_s05": (PALETTE[0], "D", "none", "KuramotoGNN, step 0.5"),
    "k0": (BLUE_RAMP[300], "s", "--", "K = 0 control"),
    "gcn": (PALETTE[1], "^", "-", "GCN"),
    "diffusion": (PALETTE[2], "D", "-.", "Diffusion (GRAND-l)"),
    "antisymmetric": (PALETTE[6], "v", "-", "Anti-Symmetric DGN"),
    "gcnii": (PALETTE[4], "P", "-", "GCNII"),
    "mlp": (TEXT_SECONDARY, "P", "--", "MLP (no propagation)"),
    "official_ref": (TEXT_SECONDARY, "s", "none", "PyG, official options"),
}

# Typography sizes (Lato 9-11 pt at 7 in / 200 dpi)
FONT_SIZE_ANNOTATION = 9.0
FONT_SIZE_TICK = 9.0
FONT_SIZE_LABEL = 10.0
FONT_SIZE_PANEL_TITLE = 11.0
FONT_SIZE_SUPTITLE = 12.0


def _pick_sans_fonts():
    """Return ordered sans-serif font list with Lato first if installed."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    order = []
    if "Lato" in installed:
        order.append("Lato")
    order.append("DejaVu Sans")
    return order


def setup():
    """Configure matplotlib rcParams and return ``matplotlib.pyplot``."""
    plt.rcdefaults()
    sans_list = _pick_sans_fonts()
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "font.family": "sans-serif",
        "font.sans-serif": sans_list,
        "font.size": FONT_SIZE_TICK,
        "text.color": TEXT,
        "figure.titlesize": FONT_SIZE_SUPTITLE,
        "figure.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlesize": FONT_SIZE_PANEL_TITLE,
        "axes.titleweight": "medium",
        "axes.titlelocation": "left",
        "axes.titlepad": 7.0,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.labelsize": FONT_SIZE_LABEL,
        "axes.labelpad": 5.0,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.72,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.72,
        "grid.linestyle": "-",
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": FONT_SIZE_TICK,
        "ytick.labelsize": FONT_SIZE_TICK,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 5.8,
        "lines.markeredgecolor": BG,
        "lines.markeredgewidth": 1.0,
        "legend.frameon": False,
        "legend.fontsize": FONT_SIZE_TICK,
    })
    return plt


def style_bar_axes(ax):
    """Apply horizontal-bar conventions: vertical hairline grid, no left spine."""
    ax.grid(axis="x", color=GRID, linewidth=0.72, linestyle="-")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=TEXT)


def set_panel_title(ax, primary, secondary=None, pad=7.0):
    """Set left-aligned panel title in medium weight with optional secondary gray suffix."""
    if not secondary:
        ax.set_title(primary, pad=pad, fontweight="medium", fontsize=FONT_SIZE_PANEL_TITLE)
        return
    ax.set_title("", pad=pad)
    t1 = ax.annotate(
        primary,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, pad),
        textcoords="offset points",
        ha="left",
        va="baseline",
        fontsize=FONT_SIZE_PANEL_TITLE,
        fontweight="medium",
        color=TEXT,
    )
    fig = ax.figure
    fig.canvas.draw()
    w_pt = t1.get_window_extent(fig.canvas.get_renderer()).width * 72.0 / fig.dpi
    ax.annotate(
        secondary,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(w_pt, pad),
        textcoords="offset points",
        ha="left",
        va="baseline",
        fontsize=FONT_SIZE_PANEL_TITLE,
        fontweight="normal",
        color=TEXT_SECONDARY,
    )


def add_suptitle(fig, text, y=0.975, x=0.08):
    """Add a left-aligned sentence-case takeaway title at the top of a figure."""
    fig.suptitle(
        text,
        x=x,
        y=y,
        ha="left",
        va="top",
        fontsize=FONT_SIZE_SUPTITLE,
        fontweight="bold",
        color=TEXT,
    )
