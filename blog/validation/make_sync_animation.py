"""Generate Figure 1 (sync_comparison.gif) for the KuramotoGNN CS224W blog post.

An animated side-by-side comparison on the 14-node two-community toy graph of
``make_sync_regimes.py`` (same graph, seed, initial phases, coupling K and
integrator):

* Left: Equation (2) without the natural-frequency term (omega_i = 0). Every
  node's phase approaches the same value.
* Right: Equation (2) with distinct natural frequencies (the same omega_i as
  the static figure). The nodes reach a common speed but keep different
  phases.

Both panels start from identical phases and show each phase relative to the
network average at that time, so a node that matches the average has an
upright hand and a gray fill. Setting every omega_i to the same value instead
of zero gives the same left panel, because a shared frequency only shifts the
average.

Usage: python make_sync_animation.py   (needs numpy, matplotlib and Pillow)
Writes ../sync_comparison.gif and prints the numbers quoted in the caption.
"""
import os

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, FancyArrowPatch
from PIL import Image

import make_sync_regimes as base
import viz_style as vs

plt = base.plt

OUT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir,
    "sync_comparison.gif")

ANIM = {
    "t_end": 10.0,        # last simulated time shown
    "frames": 84,         # moving frames
    "time_warp": 1.5,     # t = t_end * s**time_warp, slows the fast start
    "frame_ms": 80,
    "first_hold_ms": 1400,
    "last_hold_ms": 3600,
    "dpi": 150,
    "color_limit": 0.9,   # |phase - average| (rad) at which the fill saturates
}

BLUE, AQUA = base.COMM_A_BLUE, base.COMM_B_AQUA
NEUTRAL = "#dcdcdc"
CMAP = LinearSegmentedColormap.from_list("offset", [AQUA, NEUTRAL, BLUE])
NORM = Normalize(-ANIM["color_limit"], ANIM["color_limit"])
NODE_R = 0.25


def simulate():
    """Return times and mean-centered phases without and with frequencies."""
    (pos, edges, times, x0, _, omega, _, traj_with, _, vel_with) = \
        base.run_sync_simulations()
    _, _, a_ij = base.build_toy_graph()
    K = base.SIM_PARAMS["coupling_K"]
    dt = base.SIM_PARAMS["rk4_dt"]

    def rhs_without(x):
        return K * (a_ij * np.sin(x[None, :] - x[:, None])).sum(axis=1)

    traj_without = base.rk4_integrate(rhs_without, x0, dt, len(times) - 1)
    center = lambda traj: traj - traj.mean(axis=1, keepdims=True)
    return (pos, edges, times, center(traj_without), center(traj_with),
            vel_with)


def draw_graph(ax, pos, edges):
    """Draw the graph once; return the per-node artists to animate."""
    ax.set_aspect("equal")
    ax.axis("off")
    for u, v in edges:
        bridge = (u < 7) != (v < 7)
        ax.plot([pos[u, 0], pos[v, 0]], [pos[u, 1], pos[v, 1]],
                color="#a9a9a9" if bridge else "#d6d6d6",
                linewidth=1.5 if bridge else 1.1, zorder=1)
    faces, hands = [], []
    for i, (x, y) in enumerate(pos):
        face = Circle((x, y), NODE_R, facecolor=NEUTRAL,
                      edgecolor=BLUE if i < 7 else AQUA, linewidth=1.9,
                      zorder=3)
        ax.add_patch(face)
        hand, = ax.plot([x, x], [y, y + NODE_R], color=vs.TEXT,
                        linewidth=1.5, solid_capstyle="round", zorder=4)
        ax.plot([x], [y], marker="o", markersize=2.2, color=vs.TEXT,
                markeredgewidth=0, zorder=5)
        faces.append(face)
        hands.append(hand)
    for cx, name in ((-1.36, "Community A"), (1.36, "Community B")):
        ax.text(cx, -1.12, name, ha="center", va="top", fontsize=8.6,
                color=vs.TEXT_SECONDARY)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-1.42, 1.02)
    return faces, hands


def set_nodes(pos, faces, hands, offsets):
    for (x, y), face, hand, d in zip(pos, faces, hands, offsets):
        face.set_facecolor(CMAP(NORM(d)))
        # Upright hand = same phase as the average; ahead turns clockwise.
        hand.set_data([x, x + 0.86 * NODE_R * np.sin(d)],
                      [y, y + 0.86 * NODE_R * np.cos(d)])


def draw_traces(ax, t_end, ylabel):
    ax.set_xlim(-0.2, t_end + 0.45)
    ax.set_ylim(-2.25, 2.25)
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("Time t", labelpad=2.0)
    if ylabel:
        ax.set_ylabel("Phase − network average")
    else:
        ax.tick_params(labelleft=False)
    lines, heads = [], []
    for k in range(14):
        # Interleave the communities so neither always covers the other.
        i = k // 2 + (7 if k % 2 else 0)
        color = BLUE if i < 7 else AQUA
        line, = ax.plot([], [], color=color, linewidth=1.25, alpha=0.85,
                        zorder=3)
        head, = ax.plot([], [], marker="o", markersize=4.2, color=color,
                        markeredgecolor=vs.BG, markeredgewidth=0.6, zorder=4)
        lines.append((i, line))
        heads.append((i, head))
    return lines, heads


def main():
    pos, edges, times, without, with_freq, vel_with = simulate()
    pos = np.column_stack([-pos[:, 1], pos[:, 0]])  # A on the left, B right
    dt = base.SIM_PARAMS["rk4_dt"]
    t_end = ANIM["t_end"]
    i_end = int(round(t_end / dt))

    spread_0 = float(np.ptp(without[0]))
    spread_without = float(np.ptp(without[i_end]))
    spread_with = float(np.ptp(with_freq[i_end]))
    gap = float(with_freq[i_end, :7].mean() - with_freq[i_end, 7:].mean())
    clear = float(with_freq[i_end, :7].min() - with_freq[i_end, 7:].max())
    vel_ptp = float(np.ptp(vel_with[i_end]))
    assert spread_without < 0.02, spread_without
    assert vel_ptp < 0.02 and clear > 0.5, (vel_ptp, clear)
    print("=== sync_comparison.gif numerical summary ===")
    print(f"Phase spread (max - min) at t=0: {spread_0:.3f} rad (both panels)")
    print(f"Without frequencies, t={t_end:g}: spread {spread_without:.4f} rad")
    print(f"With frequencies, t={t_end:g}: spread {spread_with:.3f} rad, "
          f"mean(A) - mean(B) = {gap:.3f} rad, "
          f"velocity max - min = {vel_ptp:.5f} rad/time")

    fig = plt.figure(figsize=(vs.FIG_WIDTH_IN, 4.45), dpi=ANIM["dpi"])
    gs = fig.add_gridspec(
        nrows=2, ncols=2, left=0.085, right=0.985, top=0.845, bottom=0.185,
        wspace=0.07, hspace=0.20, height_ratios=[1.0, 0.92])
    panels = []
    titles = (
        ("Without natural frequencies", "every node ends up the same"),
        ("With natural frequencies", "KuramotoGNN: the nodes stay different"),
    )
    for col, (traj, title) in enumerate(zip((without, with_freq), titles)):
        ax_g = fig.add_subplot(gs[0, col])
        ax_t = fig.add_subplot(gs[1, col])
        faces, hands = draw_graph(ax_g, pos, edges)
        lines, heads = draw_traces(ax_t, t_end, ylabel=(col == 0))
        x_left = ax_t.get_position().x0
        fig.text(x_left, 0.965, title[0], ha="left", va="top", fontsize=10.6,
                 fontweight="bold", color=vs.TEXT)
        fig.text(x_left, 0.915, title[1], ha="left", va="top", fontsize=10.2,
                 color=vs.TEXT_SECONDARY)
        readout = ax_t.text(
            0.985, 0.955, "", transform=ax_t.transAxes, ha="right", va="top",
            fontsize=9.0, color=vs.TEXT)
        panels.append((traj, faces, hands, lines, heads, readout, ax_t))

    # End-state annotations, revealed once the outcome is visible.
    ax_l, ax_r = panels[0][6], panels[1][6]
    note_l = ax_l.annotate(
        "all 14 phases\nnearly equal", xy=(8.6, 0.0), xytext=(6.9, -1.15),
        ha="center", va="top", fontsize=9.0, color=vs.TEXT, linespacing=1.16,
        arrowprops=dict(arrowstyle="-", color=base.GRAY_DARK, lw=0.85,
                        shrinkA=2, shrinkB=3))
    y_hi = float(with_freq[i_end, :7].min()) - 0.05
    y_lo = float(with_freq[i_end, 7:].max()) + 0.05
    arrow_r = FancyArrowPatch(
        (8.6, y_lo), (8.6, y_hi), arrowstyle="<->", mutation_scale=8.5,
        color=vs.TEXT, linewidth=1.1, shrinkA=0, shrinkB=0, zorder=6)
    ax_r.add_patch(arrow_r)
    note_r = ax_r.text(
        8.35, 0.5 * (y_hi + y_lo), "gap stays", ha="right", va="center",
        fontsize=9.0, color=vs.TEXT,
        bbox=dict(facecolor=vs.BG, edgecolor="none", pad=1.5))
    end_notes = (note_l, arrow_r, note_r)

    # Footer: time, color key and provenance note.
    time_text = fig.text(0.085, 0.030, "", ha="left", va="center",
                         fontsize=10.0, fontweight="bold", color=vs.TEXT)
    cax = fig.add_axes([0.335, 0.022, 0.15, 0.018])
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=CMAP, aspect="auto")
    cax.set_xticks([])
    cax.set_yticks([])
    for side in cax.spines.values():
        side.set_visible(False)
    fig.text(0.41, 0.052, "node fill and hand: phase vs. average",
             ha="center", va="bottom", fontsize=8.2, color=vs.TEXT_SECONDARY)
    fig.text(0.329, 0.030, "behind", ha="right", va="center", fontsize=8.2,
             color=vs.TEXT_SECONDARY)
    fig.text(0.491, 0.030, "ahead", ha="left", va="center", fontsize=8.2,
             color=vs.TEXT_SECONDARY)
    fig.text(0.985, 0.030, "toy simulation, 14 nodes; not trained-model data",
             ha="right", va="center", fontsize=8.2, color=base.GRAY_DARK)

    s = np.linspace(0.0, 1.0, ANIM["frames"] + 1)
    frame_idx = np.round(t_end * s ** ANIM["time_warp"] / dt).astype(int)
    images = []
    for n, idx in enumerate(frame_idx):
        for traj, faces, hands, lines, heads, readout, _ in panels:
            set_nodes(pos, faces, hands, traj[idx])
            for i, line in lines:
                line.set_data(times[:idx + 1], traj[:idx + 1, i])
            for i, head in heads:
                head.set_data([times[idx]], [traj[idx, i]])
            readout.set_text(
                f"spread between nodes: {np.ptp(traj[idx]):.2f} rad")
        show_notes = times[idx] >= 8.6 + 0.4
        for artist in end_notes:
            artist.set_visible(bool(show_notes))
        time_text.set_text(f"time t = {times[idx]:.1f}")
        fig.canvas.draw()
        images.append(Image.fromarray(
            np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)

    # One shared palette, built from the first, a middle and the last frame.
    w, h = images[0].size
    sample = Image.new("RGB", (w, 3 * h))
    for k, im in enumerate((images[0], images[len(images) // 3], images[-1])):
        sample.paste(im, (0, k * h))
    palette = sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    # Median cut averages the background to an off-white; restore pure white.
    rgb = palette.getpalette()[:3 * 128]
    k = max(range(len(rgb) // 3), key=lambda j: sum(rgb[3 * j:3 * j + 3]))
    rgb[3 * k:3 * k + 3] = [255, 255, 255]
    palette = Image.new("P", (1, 1))
    palette.putpalette(rgb)
    frames = []
    for im in images:
        frame = im.quantize(palette=palette, dither=Image.Dither.NONE)
        # Pillow's palette lookup is approximate: pin pure white exactly.
        idx = np.array(frame)
        idx[(np.asarray(im) == 255).all(axis=-1)] = k
        fixed = Image.fromarray(idx, mode="P")
        fixed.putpalette(rgb)
        frames.append(fixed)
    durations = [ANIM["frame_ms"]] * len(frames)
    durations[0] = ANIM["first_hold_ms"]
    durations[-1] = ANIM["last_hold_ms"]
    out = os.path.normpath(OUT_PATH)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=False)
    print(f"Generated: {out} ({w}x{h}, {len(frames)} frames, "
          f"{os.path.getsize(out):,} bytes)")
    return images


if __name__ == "__main__":
    main()
