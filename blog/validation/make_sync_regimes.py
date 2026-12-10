"""Generate Figure 1 (sync_regimes.png) for the KuramotoGNN CS224W blog post.

Replaces both ``kuramoto_circle.png`` and ``diffusion_vs_kuramoto.png`` with a
single three-panel figure (7.0 x 3.00 in at 200 dpi) on the 14-node
two-community toy graph:
1. Left: the 14-node two-community toy graph (Community A in blue #257de0,
   Community B in aqua #00b894).
2. Middle ("Equal frequencies: phases converge"): phase x_i(t) vs. time t
   under Equation (2) with equal natural frequencies omega_i = omega_0 > 0;
   the phases approach one trajectory (finite-time spread about 0.001 rad).
3. Right ("Distinct frequencies: speeds align; phase offsets remain"): phase x_i(t) vs.
   time t from the identical initial phases x_i(0), with community frequencies
   omega_i = omega_0 +/- delta + jitter_i and the same coupling K, showing
   frequency locking (common velocity, persistent phase gap).
"""
import os
import sys
import numpy as np

FIGS_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(FIGS_DIR) and FIGS_DIR not in sys.path:
    sys.path.insert(0, FIGS_DIR)

import viz_style as vs

plt = vs.setup()
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["mathtext.default"] = "regular"

from matplotlib.patches import FancyArrowPatch

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BG = vs.BG
TEXT = vs.TEXT
TEXT_SECONDARY = vs.TEXT_SECONDARY
AXIS = vs.AXIS
GRID = vs.GRID

COMM_A_BLUE = vs.PALETTE[0]  # #257de0
COMM_B_AQUA = vs.PALETTE[2]  # #00b894
GRAY_DARK = "#8a8a8a"
GRAY_LIGHT = "#d0d0d0"

# ---------------------------------------------------------------------------
# Recorded simulation parameters
# ---------------------------------------------------------------------------
SIM_PARAMS = {
    "seed": 16,
    "num_nodes": 14,
    "community_sizes": (7, 7),
    "bridge_edges": [(1, 8), (6, 13)],
    "x0_std": 1.15,          # i.i.d. Normal(0, x0_std^2), zero-centered, shared by both panels
    "omega0": 0.40,          # positive base frequency so all trajectories slope upward
    "delta": 0.31,           # community frequency offset: +delta for A, -delta for B
    "jitter_std": 0.035,     # within-community Normal(0, jitter_std^2) frequency jitter
    "coupling_K": 5.0,       # coupling strength K in Equation (2) (identical in both panels)
    "integrator": "fixed-step 4th-order Runge-Kutta (classical RK4)",
    "rk4_dt": 0.05,
    "t_max": 15.0,
}


def build_toy_graph():
    """Construct the planar 14-node two-community graph and row-normalized weights."""
    # Vertical stacking of the two 7-node wheel-and-ring communities:
    # Community A (0..6) on top, Community B (7..13) on bottom, joined by (1, 8) and (6, 13).
    cx_a, cy_a, r = 0.0, +1.36, 0.74
    # Angles chosen so nodes 1 (bottom-left) and 6 (bottom-right) face Community B cleanly
    angles_a = np.deg2rad([240, 180, 120, 60, 0, 300])
    pos_a = [(cx_a, cy_a)] + [
        (cx_a + r * np.cos(a), cy_a + r * np.sin(a)) for a in angles_a
    ]

    cx_b, cy_b = 0.0, -1.36
    # Mirror angles so nodes 8 (top-left) and 13 (top-right) meet nodes 1 and 6 vertically
    angles_b = np.deg2rad([120, 180, 240, 300, 0, 60])
    pos_b = [(cx_b, cy_b)] + [
        (cx_b + r * np.cos(a), cy_b + r * np.sin(a)) for a in angles_b
    ]

    pos = np.array(pos_a + pos_b)

    edges = [
        # Community A ring and spokes
        (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1),
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
        # Community B ring and spokes
        (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 8),
        (7, 8), (7, 9), (7, 10), (7, 11), (7, 12), (7, 13),
        # Two inter-community bridge edges
        (1, 8), (6, 13),
    ]

    n = len(pos)
    adj = np.zeros((n, n), dtype=float)
    for u, v in edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    # Row-normalized weights summing to 1 per node (matches Eq. 2 default target-softmax)
    weights = adj / adj.sum(axis=1, keepdims=True)
    return pos, edges, weights


def rk4_integrate(rhs, y0, dt, steps):
    """Fixed-step 4th-order Runge-Kutta integrator."""
    y = y0.copy()
    history = [y.copy()]
    for _ in range(steps):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        history.append(y.copy())
    return np.array(history)


def run_sync_simulations():
    """Simulate equal-frequency and distinct-frequency regimes from identical x(0)."""
    pos, edges, a_ij = build_toy_graph()
    rng = np.random.default_rng(SIM_PARAMS["seed"])

    # Identical unstructured initial phases in both panels
    x0 = rng.normal(0.0, SIM_PARAMS["x0_std"], SIM_PARAMS["num_nodes"])
    x0 -= x0.mean()

    omega0 = SIM_PARAMS["omega0"]
    delta = SIM_PARAMS["delta"]
    jitter_std = SIM_PARAMS["jitter_std"]
    K = SIM_PARAMS["coupling_K"]
    dt = SIM_PARAMS["rk4_dt"]
    t_max = SIM_PARAMS["t_max"]
    steps = int(round(t_max / dt))
    times = np.linspace(0.0, steps * dt, steps + 1)

    omega_equal = np.full(SIM_PARAMS["num_nodes"], omega0, dtype=float)

    jitter_a = rng.normal(0.0, jitter_std, 7)
    jitter_b = rng.normal(0.0, jitter_std, 7)
    omega_distinct = np.concatenate([
        omega0 + delta + jitter_a,
        omega0 - delta + jitter_b,
    ])

    def make_rhs(omega_vec):
        def rhs(x):
            return omega_vec + K * (a_ij * np.sin(x[None, :] - x[:, None])).sum(axis=1)
        return rhs

    rhs_eq = make_rhs(omega_equal)
    rhs_dist = make_rhs(omega_distinct)

    traj_eq = rk4_integrate(rhs_eq, x0, dt, steps)
    traj_dist = rk4_integrate(rhs_dist, x0, dt, steps)

    vel_eq = np.array([rhs_eq(x) for x in traj_eq])
    vel_dist = np.array([rhs_dist(x) for x in traj_dist])

    return pos, edges, times, x0, omega_equal, omega_distinct, traj_eq, traj_dist, vel_eq, vel_dist


def verify_and_print_metrics(times, x0, omega_distinct, traj_eq, traj_dist, vel_dist):
    """Verify and print late-time convergence, velocity locking, and constant gap."""
    dt = SIM_PARAMS["rk4_dt"]
    idx_10 = int(round(10.0 / dt))
    idx_12 = int(round(12.0 / dt))
    idx_15 = len(times) - 1

    # Equal-frequency phase convergence
    eq_spread_0 = float(np.ptp(traj_eq[0]))
    eq_spread_end = float(np.ptp(traj_eq[idx_15]))

    # Distinct-frequency velocity locking
    vel_std_0 = float(np.std(vel_dist[0]))
    vel_ptp_0 = float(np.ptp(vel_dist[0]))
    vel_std_end = float(np.std(vel_dist[idx_15]))
    vel_ptp_end = float(np.ptp(vel_dist[idx_15]))
    vel_mean_end = float(np.mean(vel_dist[idx_15]))

    # Inter-community phase gap constancy over late time [10, 15]
    gaps_late = traj_dist[idx_10:, :7].mean(axis=1) - traj_dist[idx_10:, 7:].mean(axis=1)
    gap_10 = float(traj_dist[idx_10, :7].mean() - traj_dist[idx_10, 7:].mean())
    gap_12 = float(traj_dist[idx_12, :7].mean() - traj_dist[idx_12, 7:].mean())
    gap_15 = float(traj_dist[idx_15, :7].mean() - traj_dist[idx_15, 7:].mean())
    gap_late_drift = float(np.ptp(gaps_late))
    clear_gap_15 = float(traj_dist[idx_15, :7].min() - traj_dist[idx_15, 7:].max())

    assert eq_spread_end < 0.005, f"Equal-frequency phases did not converge: {eq_spread_end}"
    assert vel_std_end < 0.005, f"Late-time velocity std not near 0: {vel_std_end}"
    assert vel_ptp_end < 0.01, f"Late-time velocity max-min not near 0: {vel_ptp_end}"
    assert gap_late_drift < 0.03, f"Late-time phase gap drifted too much: {gap_late_drift}"
    assert clear_gap_15 > 0.5, f"Bundles do not have a clear visual gap: {clear_gap_15}"

    print("=== sync_regimes.png numerical verification ===")
    print(
        f"Parameters: seed={SIM_PARAMS['seed']}, N={SIM_PARAMS['num_nodes']}, "
        f"omega0={SIM_PARAMS['omega0']}, delta={SIM_PARAMS['delta']}, "
        f"jitter_std={SIM_PARAMS['jitter_std']}, K={SIM_PARAMS['coupling_K']}, "
        f"dt={SIM_PARAMS['rk4_dt']}, T={SIM_PARAMS['t_max']} ({SIM_PARAMS['integrator']})"
    )
    print(
        f"Initial phases x(0): range={eq_spread_0:.4f} rad, "
        f"mean(A)-mean(B)={float(x0[:7].mean() - x0[7:].mean()):+.4f} rad"
    )
    print(
        f"Distinct frequencies omega_i: A mean={float(omega_distinct[:7].mean()):.4f} "
        f"(std={float(omega_distinct[:7].std()):.4f}), "
        f"B mean={float(omega_distinct[7:].mean()):.4f} "
        f"(std={float(omega_distinct[7:].std()):.4f})"
    )
    print(
        f"Middle panel (equal omega_i): phase max-min={eq_spread_0:.4f} (t=0) -> "
        f"{eq_spread_end:.6f} rad (t={times[idx_15]:.1f})"
    )
    print(
        f"Right panel (distinct omega_i) velocity spread: "
        f"std={vel_std_0:.4f}, max-min={vel_ptp_0:.4f} (t=0) -> "
        f"std={vel_std_end:.6f}, max-min={vel_ptp_end:.6f} (t={times[idx_15]:.1f}), "
        f"mean locked velocity={vel_mean_end:.4f} rad/time"
    )
    print(
        f"Right panel inter-community gap mean(x_A)-mean(x_B): "
        f"t=10: {gap_10:.4f}, t=12: {gap_12:.4f}, t=15: {gap_15:.4f} rad "
        f"(max-min drift over t in [10, 15] = {gap_late_drift:.4f} rad; "
        f"inner bundle clearance at t=15 = {clear_gap_15:.4f} rad)"
    )


def make_sync_regimes():
    """Render viz/concept/sync_regimes.png (7.0 x 3.06 in at 200 dpi)."""
    (
        pos, edges, times, x0,
        omega_equal, omega_distinct,
        traj_eq, traj_dist, vel_eq, vel_dist,
    ) = run_sync_simulations()
    verify_and_print_metrics(times, x0, omega_distinct, traj_eq, traj_dist, vel_dist)

    fig = plt.figure(figsize=(vs.FIG_WIDTH_IN, 3.06), dpi=vs.FIG_DPI)
    fig.patch.set_facecolor(BG)

    gs = fig.add_gridspec(
        nrows=1,
        ncols=3,
        left=0.015,
        right=0.985,
        top=0.815,
        bottom=0.220,
        wspace=0.22,
        width_ratios=[0.62, 1.32, 1.32],
    )

    # -----------------------------------------------------------------------
    # Panel 1 (Left): Toy 14-node two-community graph
    # -----------------------------------------------------------------------
    ax_g = fig.add_subplot(gs[0, 0])
    ax_g.set_aspect("equal")
    ax_g.axis("off")

    for u, v in edges:
        is_bridge = (u < 7) != (v < 7)
        ax_g.plot(
            [pos[u, 0], pos[v, 0]],
            [pos[u, 1], pos[v, 1]],
            color="#b6b6b6" if is_bridge else "#dedede",
            linewidth=1.25 if is_bridge else 0.95,
            zorder=1,
        )

    node_colors = [COMM_A_BLUE] * 7 + [COMM_B_AQUA] * 7
    ax_g.scatter(
        pos[:, 0],
        pos[:, 1],
        s=74,
        c=node_colors,
        edgecolors=BG,
        linewidths=1.25,
        zorder=3,
    )

    # Community labels in ink (adjacent nodes carry the hue)
    ax_g.text(0.0, +2.42, "Community A", ha="center", va="bottom", fontsize=9.0, fontweight="medium", color=TEXT)
    ax_g.text(0.0, -2.42, "Community B", ha="center", va="top", fontsize=9.0, fontweight="medium", color=TEXT)

    ax_g.set_xlim(-1.18, 1.18)
    ax_g.set_ylim(-2.88, 2.88)

    # -----------------------------------------------------------------------
    # Helper to plot 14 interleaved community trajectories
    # -----------------------------------------------------------------------
    def plot_trajectories(ax, traj, blend_converged=False):
        alpha_v = 0.72 if blend_converged else 0.84
        for k in range(7):
            if k % 2 == 0:
                ax.plot(times, traj[:, k], color=COMM_A_BLUE, linewidth=1.30, alpha=alpha_v, zorder=3 + 0.02 * k)
                ax.plot(times, traj[:, 7 + k], color=COMM_B_AQUA, linewidth=1.30, alpha=alpha_v, zorder=3.01 + 0.02 * k)
            else:
                ax.plot(times, traj[:, 7 + k], color=COMM_B_AQUA, linewidth=1.30, alpha=alpha_v, zorder=3 + 0.02 * k)
                ax.plot(times, traj[:, k], color=COMM_A_BLUE, linewidth=1.30, alpha=alpha_v, zorder=3.01 + 0.02 * k)

    ylim_shared = (-2.6, 7.3)
    yticks_shared = [-2, 0, 2, 4, 6]
    xticks_shared = [0, 5, 10, 15]

    # -----------------------------------------------------------------------
    # Panel 2 (Middle): Equal frequencies: phases converge
    # -----------------------------------------------------------------------
    ax_m = fig.add_subplot(gs[0, 1])
    plot_trajectories(ax_m, traj_eq, blend_converged=True)
    ax_m.set_xlim(-0.3, 15.8)
    ax_m.set_ylim(*ylim_shared)
    ax_m.set_xticks(xticks_shared)
    ax_m.set_yticks(yticks_shared)
    ax_m.set_xlabel("Time t")
    ax_m.set_ylabel(r"Phase $x_i(t)$")

    # Quiet direct annotation on the merged line (centered between y=0 and y=2 gridlines)
    t_ann_m = 10.6
    idx_ann_m = int(round(t_ann_m / SIM_PARAMS["rk4_dt"]))
    y_ann_m = float(traj_eq[idx_ann_m].mean())
    ax_m.annotate(
        "all 14 phases approach\none trajectory",
        xy=(t_ann_m, y_ann_m),
        xytext=(6.2, 1.62),
        ha="left",
        va="top",
        fontsize=9.0,
        color=TEXT_SECONDARY,
        linespacing=1.16,
        arrowprops=dict(arrowstyle="-", color=GRAY_DARK, lw=0.85, shrinkA=2, shrinkB=4),
    )

    # -----------------------------------------------------------------------
    # Panel 3 (Right): Distinct frequencies: speeds align; phase offsets remain
    # -----------------------------------------------------------------------
    ax_r = fig.add_subplot(gs[0, 2])
    plot_trajectories(ax_r, traj_dist, blend_converged=False)
    ax_r.set_xlim(-0.3, 15.8)
    ax_r.set_ylim(*ylim_shared)
    ax_r.set_xticks(xticks_shared)
    ax_r.set_yticks(yticks_shared)
    ax_r.set_xlabel("Time t")

    dt = SIM_PARAMS["rk4_dt"]

    # Annotation 1: "same slope = same velocity" with a small slope triangle on upper bundle
    t1_tri, t2_tri = 7.3, 9.7
    i1_tri, i2_tri = int(round(t1_tri / dt)), int(round(t2_tri / dt))
    pad_tri = 0.06
    y1_tri = float(traj_dist[i1_tri, :7].max()) + pad_tri
    y2_tri = float(traj_dist[i2_tri, :7].max()) + pad_tri
    # Right-angle corner above-left at (t1_tri, y2_tri) in open white space
    ax_r.plot(
        [t1_tri, t1_tri, t2_tri, t1_tri],
        [y1_tri, y2_tri, y2_tri, y1_tri],
        color=TEXT,
        linewidth=1.05,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )
    ax_r.text(
        t1_tri - 0.35, 5.02,
        "same slope =\nsame velocity",
        ha="right",
        va="center",
        fontsize=9.0,
        color=TEXT,
        linespacing=1.16,
    )

    # Annotation 2: "gap kept = phase difference" with vertical double arrow between bundles at late t
    t_gap = 14.35
    idx_gap = int(round(t_gap / dt))
    y_hi = float(traj_dist[idx_gap, :7].min()) - 0.04
    y_lo = float(traj_dist[idx_gap, 7:].max()) + 0.04
    y_mid = 0.5 * (y_hi + y_lo)

    dbl_arrow = FancyArrowPatch(
        (t_gap, y_lo),
        (t_gap, y_hi),
        arrowstyle="<->",
        mutation_scale=8.5,
        color=TEXT,
        linewidth=1.15,
        shrinkA=0,
        shrinkB=0,
        zorder=6,
    )
    ax_r.add_patch(dbl_arrow)

    # Zero-crossing elbow leader from midpoint inside the gap, around the right tip (t=15),
    # down into the open lower-right band between y=0 and y=2 gridlines
    t_elbow = 15.38
    y_lbl_top = 1.62
    ax_r.plot(
        [t_gap + 0.16, t_elbow, t_elbow],
        [y_mid, y_mid, y_lbl_top + 0.18],
        color=GRAY_DARK,
        linewidth=0.85,
        zorder=4,
    )
    ax_r.text(
        15.48, y_lbl_top,
        "gap kept =\nphase difference",
        ha="right",
        va="top",
        fontsize=9.0,
        color=TEXT,
        linespacing=1.16,
    )

    # -----------------------------------------------------------------------
    # Aligned panel titles at top (no figure headline)
    # -----------------------------------------------------------------------
    y_title_top = 0.955
    bb_g = ax_g.get_position()
    bb_m = ax_m.get_position()
    bb_r = ax_r.get_position()

    fig.text(
        0.5 * (bb_g.x0 + bb_g.x1), y_title_top,
        "toy graph:\n2 communities",
        ha="center", va="top", fontsize=9.8, fontweight="medium", color=TEXT, linespacing=1.18,
    )
    fig.text(
        bb_m.x0, y_title_top,
        "Equal frequencies:\nphases converge",
        ha="left", va="top", fontsize=10.2, fontweight="medium", color=TEXT, linespacing=1.18,
    )
    fig.text(
        bb_r.x0, y_title_top,
        "Distinct frequencies:\nspeeds align; phase offsets remain",
        ha="left", va="top", fontsize=10.2, fontweight="medium", color=TEXT, linespacing=1.18,
    )

    # Small corner note, well clear below the x-axis labels
    fig.text(
        0.985, 0.014,
        "toy simulation, 14 nodes; not trained-model data",
        ha="right", va="bottom", fontsize=9.0, color=GRAY_DARK,
    )

    out_path = os.path.join(OUT_DIR, "sync_regimes.png")
    fig.savefig(out_path, dpi=vs.FIG_DPI)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = make_sync_regimes()
    print("Generated:", p)
