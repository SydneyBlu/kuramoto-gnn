"""Differentiable simulation and system identification with KuramotoConv.

Demonstrates `KuramotoConv` (with `attention=False`, C = 1, float64, CPU)
as a differentiable simulator of the classical Kuramoto model on a graph:

    dx_i/dt = omega_i + sum_j a_ij sin(x_j - x_i).

With `attention=False`, the given `edge_weight` tensor enters directly as
a_ij (self-loops added by default have weight 1 and contribute sin(0) = 0),
so gradients flow through the RK4 solver to `edge_weight`, `omega`, and `x`.

Three selectable parts (`--parts`):
* `transition`: forward simulation on an Erdos-Renyi graph (N = 200) and on
  KarateClub (N = 34), sweeping global coupling K and reporting the
  time-averaged order parameter r = |mean_j exp(i x_j)| over the second
  half of the run.
* `coupling`: recovering a global coupling strength K* (in the partially
  synchronized regime of KarateClub) from phase observations with optional
  Gaussian phase noise (`--noise`), fitting K via Adam with
  `edge_weight = K * ones` through chained `KuramotoConv` calls.
* `weights`: recovering all 78 symmetric undirected edge weights on
  KarateClub from trajectories with known natural frequencies, using a
  softplus positivity parametrization and symmetric edge tying.

Usage (from the repository root):
    python benchmark/kuramoto_gnn/system_identification.py \
        --out benchmark/kuramoto_gnn/results/sysid/results.json \
        --fig benchmark/kuramoto_gnn/results/sysid/system_identification.png
"""
import argparse
import json
import math
import os
import os.path as osp
import statistics
import time

import torch
import torch.nn.functional as F

from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.datasets import KarateClub
from torch_geometric.utils import erdos_renyi_graph

from common import seed_everything
from plot_style import GRID, SERIES, TEXT, TEXT_SECONDARY, setup

PART_NAMES = ['transition', 'coupling', 'weights']
DEFAULT_K_VALUES = [
    0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5,
    0.6, 0.75, 0.9, 1.1, 1.3, 1.6, 2.0,
]
DEFAULT_NOISE = [0.0, 0.05, 0.1, 0.2]


def order_parameter(x):
    r"""Kuramoto order parameter :math:`r = |\frac{1}{N}\sum_j e^{i x_j}|`."""
    return math.hypot(x.cos().mean().item(), x.sin().mean().item())


def canonical_undirected_edges(edge_index):
    r"""Returns canonical undirected edge endpoints :obj:`(u, v)` with
    :math:`u < v` and the symmetrically ordered directed :obj:`edge_index`
    formed by concatenating :obj:`(u, v)` and :obj:`(v, u)`."""
    row, col = edge_index
    mask = row < col
    u, v = row[mask], col[mask]
    sym_edge_index = torch.cat(
        [torch.stack([u, v], dim=0), torch.stack([v, u], dim=0)], dim=1)
    return u, v, sym_edge_index


def batch_graph(edge_index, num_nodes, num_copies):
    r"""Stacks :obj:`num_copies` disjoint copies of a graph into one
    :obj:`edge_index` so multiple trajectories integrate together with
    :obj:`C = 1` channel."""
    parts = [edge_index + b * num_nodes for b in range(num_copies)]
    return torch.cat(parts, dim=1)


def safe_rk4_step(dt, base_step, coupling, max_degree):
    r"""Returns a step size that divides :obj:`dt` evenly and satisfies
    :math:`h \cdot |K| \cdot (2 d_{\max}) \le 1.0 < 2.785` (well inside the
    RK4 real stability interval)."""
    limit = (0.5 / (abs(coupling) * max_degree)
             if coupling != 0.0 and max_degree > 0 else base_step)
    target = min(base_step, limit)
    num_sub = max(1, math.ceil(dt / target - 1e-12))
    return dt / num_sub


@torch.no_grad()
def simulate_observations(conv, x0, edge_index, edge_weight, omega, num_obs):
    r"""Chains :obj:`num_obs` calls to :obj:`conv` from :obj:`x0` and returns
    the stacked states at :math:`t_1, \dots, t_M`."""
    states = []
    x = x0
    for _ in range(num_obs):
        x = conv(x, edge_index, edge_weight, omega=omega)
        states.append(x)
    return torch.stack(states, dim=0)


def rollout_loss(conv, x0, x_obs, edge_index, edge_weight, omega):
    r"""Chains :obj:`conv` from :obj:`x0` and computes
    :math:`\mathrm{mean}(1 - \cos(x_{\mathrm{pred}} - x_{\mathrm{obs}}))`
    over all observation times and nodes."""
    x = x0
    total = x0.new_zeros(())
    num_obs = x_obs.size(0)
    for m in range(num_obs):
        x = conv(x, edge_index, edge_weight, omega=omega)
        total = total + (1.0 - torch.cos(x - x_obs[m])).mean()
    return total / num_obs


def pearson_corr(a, b):
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = (a_c.square().sum() * b_c.square().sum()).sqrt().item()
    if denom == 0.0:
        return float('nan')
    return float((a_c * b_c).sum().item() / denom)


def relative_l2(pred, target):
    denom = target.norm().item()
    if denom == 0.0:
        return float('nan')
    return float((pred - target).norm().item() / denom)


def run_transition(args):
    r"""Part (a): synchronization transition :math:`r(K)` on an Erdos-Renyi
    graph and on KarateClub."""
    seed_everything(args.seed)
    er_nodes, er_prob = 200, 0.05
    er_edge_index = erdos_renyi_graph(er_nodes, er_prob, directed=False)
    karate = KarateClub()[0]

    graphs = [
        ('erdos_renyi', f'Erdős–Rényi (N={er_nodes})', er_nodes,
         er_edge_index),
        ('karate', f'KarateClub (N={karate.num_nodes})', karate.num_nodes,
         karate.edge_index),
    ]

    sim_time = args.sim_time
    half_time = sim_time / 2.0
    num_samples = max(1, round(half_time / 0.5))
    dt_sample = half_time / num_samples
    base_step = 0.025

    out = dict(
        k_values=list(args.k_values),
        sim_time=sim_time,
        dt_sample=dt_sample,
        base_step_size=base_step,
        graphs={},
    )

    for key, label, num_nodes, edge_index in graphs:
        t0 = time.perf_counter()
        omega = torch.randn(num_nodes, 1, dtype=torch.float64)
        x0 = 2.0 * math.pi * torch.rand(num_nodes, 1, dtype=torch.float64)
        deg = torch.bincount(edge_index[1], minlength=num_nodes)
        max_deg = int(deg.max().item()) if deg.numel() > 0 else 1

        r_mean, r_std = [], []
        for k in args.k_values:
            h_k = safe_rk4_step(dt_sample, base_step, k, max_deg)
            conv_warmup = KuramotoConv(1, coupling=1.0, time=half_time,
                                       attention=False, method='rk4',
                                       step_size=h_k)
            conv_step = KuramotoConv(1, coupling=1.0, time=dt_sample,
                                     attention=False, method='rk4',
                                     step_size=h_k)
            edge_weight = torch.full((edge_index.size(1), ), k,
                                     dtype=torch.float64)
            with torch.no_grad():
                x = conv_warmup(x0, edge_index, edge_weight, omega=omega)
                rs = [order_parameter(x)]
                for _ in range(num_samples):
                    x = conv_step(x, edge_index, edge_weight, omega=omega)
                    rs.append(order_parameter(x))
            r_mean.append(statistics.mean(rs))
            r_std.append(statistics.pstdev(rs))

        wall = time.perf_counter() - t0
        num_undir = edge_index.size(1) // 2
        out['graphs'][key] = dict(
            label=label,
            num_nodes=num_nodes,
            num_undirected_edges=num_undir,
            mean_degree=edge_index.size(1) / num_nodes,
            max_degree=max_deg,
            r_mean=r_mean,
            r_std=r_std,
            wall_sec=wall,
        )
        print(f'[transition] {label}: {num_undir} edges, '
              f'r(K={args.k_values[0]:g})={r_mean[0]:.3f} -> '
              f'r(K={args.k_values[-1]:g})={r_mean[-1]:.3f} '
              f'({wall:.1f} s)', flush=True)

    return out


def run_coupling(args):
    r"""Part (b): recover global coupling strength :math:`K^*` on KarateClub
    by Adam through chained :class:`KuramotoConv` calls."""
    seed_everything(args.seed + 1)
    karate = KarateClub()[0]
    num_nodes = karate.num_nodes
    edge_index = karate.edge_index
    deg = torch.bincount(edge_index[1], minlength=num_nodes)
    max_deg = int(deg.max().item())

    k_true = args.k_true
    k_init = args.k_init
    num_obs = 10
    dt = 0.2
    num_traj = 3
    iters = args.iters_k
    lr = 0.04
    max_k = max(abs(k_true), abs(k_init), 1.0)
    # KarateClub has lambda_max(L) ~= 18.1, so h = 0.05 is well inside RK4's
    # stability interval for |K| <= 1 and is refined for larger K:
    step_size = dt / max(
        1, math.ceil(dt / min(0.05, 1.0 / (max_k * (max_deg + 2))) - 1e-12))

    batch_ei = batch_graph(edge_index, num_nodes, num_traj)
    batch_ones = torch.ones(batch_ei.size(1), dtype=torch.float64)
    omega = torch.randn(num_nodes, 1, dtype=torch.float64)
    omega_batch = omega.repeat(num_traj, 1)
    x0_true = 2.0 * math.pi * torch.rand(num_traj * num_nodes, 1,
                                         dtype=torch.float64)

    conv = KuramotoConv(1, coupling=1.0, time=dt, attention=False,
                        method='rk4', step_size=step_size)
    x_true = simulate_observations(conv, x0_true, batch_ei,
                                   k_true * batch_ones, omega_batch, num_obs)

    # Share unit-normal noise draws across noise levels for a direct
    # comparison as sigma increases:
    eps0 = torch.randn_like(x0_true)
    eps_obs = torch.randn_like(x_true)

    runs = []
    for sigma in args.noise:
        t0 = time.perf_counter()
        x0_obs = x0_true + sigma * eps0
        x_obs = x_true + sigma * eps_obs

        k_est = torch.tensor(k_init, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([k_est], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=iters, eta_min=1e-4)

        k_history = [float(k_est.item())]
        loss_history = []
        for _ in range(iters):
            optimizer.zero_grad()
            edge_weight = k_est * batch_ones
            loss = rollout_loss(conv, x0_obs, x_obs, batch_ei, edge_weight,
                                omega_batch)
            loss.backward()
            optimizer.step()
            scheduler.step()
            k_history.append(float(k_est.item()))
            loss_history.append(float(loss.item()))

        wall = time.perf_counter() - t0
        k_final = float(k_est.item())
        rel_err = (abs(k_final - k_true) / abs(k_true)
                   if k_true != 0.0 else float('nan'))
        final_loss = loss_history[-1] if loss_history else float('nan')
        runs.append(dict(
            noise=sigma,
            k_history=k_history,
            loss_history=loss_history,
            k_final=k_final,
            rel_error=rel_err,
            final_loss=final_loss,
            wall_sec=wall,
        ))
        print(f'[coupling] sigma={sigma:g}: K_fit={k_final:.5f} '
              f'(true {k_true:g}, rel err {100 * rel_err:.2f}%, '
              f'loss {final_loss:.2e}, {wall:.1f} s)', flush=True)

    return dict(
        graph='karate',
        num_nodes=num_nodes,
        num_undirected_edges=edge_index.size(1) // 2,
        k_true=k_true,
        k_init=k_init,
        num_obs=num_obs,
        dt=dt,
        step_size=step_size,
        num_traj=num_traj,
        iters=iters,
        lr=lr,
        runs=runs,
    )


def run_weights(args):
    r"""Part (c): recover all symmetric undirected edge weights on KarateClub
    with a softplus positivity parametrization."""
    seed_everything(args.seed + 2)
    karate = KarateClub()[0]
    num_nodes = karate.num_nodes
    u, _, sym_ei = canonical_undirected_edges(karate.edge_index)
    num_undir = u.size(0)
    assert sym_ei.size(1) == karate.edge_index.size(1)

    w_low, w_high = 0.2, 1.0
    w_init = 0.5
    num_obs = 5
    dt = 0.2
    step_size = 0.05
    num_traj = 16
    iters = args.iters_w
    lr = 0.05

    w_true = w_low + (w_high - w_low) * torch.rand(num_undir,
                                                   dtype=torch.float64)
    omega = torch.randn(num_nodes, 1, dtype=torch.float64)
    batch_ei = batch_graph(sym_ei, num_nodes, num_traj)
    omega_batch = omega.repeat(num_traj, 1)
    x0 = 2.0 * math.pi * torch.rand(num_traj * num_nodes, 1,
                                    dtype=torch.float64)

    conv = KuramotoConv(1, coupling=1.0, time=dt, attention=False,
                        method='rk4', step_size=step_size)
    w_true_batch = torch.cat([w_true, w_true], dim=0).repeat(num_traj)
    x_obs = simulate_observations(conv, x0, batch_ei, w_true_batch,
                                  omega_batch, num_obs)

    raw_init = math.log(math.expm1(w_init))
    raw_w = torch.full((num_undir, ), raw_init, dtype=torch.float64,
                       requires_grad=True)
    optimizer = torch.optim.Adam([raw_w], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=iters, eta_min=1e-4)

    t0 = time.perf_counter()
    loss_history = []
    for _ in range(iters):
        optimizer.zero_grad()
        w_undir = F.softplus(raw_w)
        w_sym = torch.cat([w_undir, w_undir], dim=0)
        edge_weight = w_sym.repeat(num_traj)
        loss = rollout_loss(conv, x0, x_obs, batch_ei, edge_weight,
                            omega_batch)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_history.append(float(loss.item()))
    wall = time.perf_counter() - t0

    w_fit = F.softplus(raw_w).detach()
    pearson = pearson_corr(w_fit, w_true)
    rel_l2 = relative_l2(w_fit, w_true)
    mean_rel = float(((w_fit - w_true).abs() / w_true.abs()).mean().item())
    final_loss = loss_history[-1] if loss_history else float('nan')
    print(f'[weights] {num_undir} edges: Pearson r={pearson:.5f}, '
          f'rel L2={100 * rel_l2:.2f}%, mean rel={100 * mean_rel:.2f}%, '
          f'loss {final_loss:.2e} ({wall:.1f} s)', flush=True)

    return dict(
        graph='karate',
        num_nodes=num_nodes,
        num_undirected_edges=num_undir,
        w_range=[w_low, w_high],
        w_init=w_init,
        num_obs=num_obs,
        dt=dt,
        step_size=step_size,
        num_traj=num_traj,
        iters=iters,
        lr=lr,
        w_true=w_true.tolist(),
        w_fit=w_fit.tolist(),
        loss_history=loss_history,
        pearson=pearson,
        rel_l2_error=rel_l2,
        mean_rel_error=mean_rel,
        final_loss=final_loss,
        wall_sec=wall,
    )


def print_summary(results):
    print('\n=== Summary ===')
    if 'transition' in results:
        tr = results['transition']
        ks = tr['k_values']
        print('\n(a) Synchronization transition (time-averaged order r)')
        print('graph                   N    edges   r(K_min)  r(K_max)  '
              'K(r>=0.5)  wall (s)')
        for g in tr['graphs'].values():
            rm = g['r_mean']
            k_half = next((f'{k:.2f}' for k, r in zip(ks, rm) if r >= 0.5),
                          'n/a')
            print(f'{g["label"]:22s} {g["num_nodes"]:3d}  '
                  f'{g["num_undirected_edges"]:6d}     '
                  f'{rm[0]:6.3f}    {rm[-1]:6.3f}     '
                  f'{k_half:>6s}   {g["wall_sec"]:7.1f}')

    if 'coupling' in results:
        cp = results['coupling']
        print(f'\n(b) Global coupling recovery (KarateClub, '
              f'K*={cp["k_true"]:g}, init={cp["k_init"]:g}, '
              f'{cp["iters"]} Adam iters)')
        print('noise   K_fit     rel_err (%)  final_loss  wall (s)')
        for run in cp['runs']:
            print(f'{run["noise"]:5.2f}  {run["k_final"]:8.5f}  '
                  f'{100 * run["rel_error"]:10.3f}   '
                  f'{run["final_loss"]:10.2e}   {run["wall_sec"]:7.1f}')

    if 'weights' in results:
        wt = results['weights']
        print(f'\n(c) Edge weight recovery (KarateClub, '
              f'{wt["num_undirected_edges"]} undirected edges, '
              f'{wt["iters"]} Adam iters)')
        print('Pearson r  rel_L2 (%)  mean_rel (%)  final_loss  wall (s)')
        print(f'{wt["pearson"]:9.5f}  {100 * wt["rel_l2_error"]:10.3f}  '
              f'{100 * wt["mean_rel_error"]:12.3f}  '
              f'{wt["final_loss"]:10.2e}   {wt["wall_sec"]:7.1f}')


def plot_figure(results, fig_path):
    os.makedirs(osp.dirname(osp.abspath(fig_path)), exist_ok=True)
    plt = setup()
    palette = [
        SERIES['kuramoto'][0],
        SERIES['diffusion'][0],
        SERIES['gcn'][0],
        SERIES['kuramoto_omega0'][0],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))

    # Panel (a): Synchronization transition.
    ax = axes[0]
    ax.set_title('(a) Synchronization transition')
    if 'transition' in results:
        tr = results['transition']
        ks = tr['k_values']
        styles = [
            ('erdos_renyi', SERIES['kuramoto'][0], 'o'),
            ('karate', SERIES['kuramoto_omega0'][0], 's'),
        ]
        for key, color, marker in styles:
            if key not in tr['graphs']:
                continue
            g = tr['graphs'][key]
            rm, rs = g['r_mean'], g['r_std']
            low = [max(0.0, m - s) for m, s in zip(rm, rs)]
            high = [min(1.0, m + s) for m, s in zip(rm, rs)]
            ax.fill_between(ks, low, high, color=color, alpha=0.15,
                            linewidth=0)
            ax.plot(ks, rm, color=color, marker=marker, label=g['label'])
        k_star = results.get('coupling', {}).get(
            'k_true', results.get('config', {}).get('k_true'))
        if k_star is not None and min(ks) <= k_star <= max(ks):
            ax.axvline(k_star, color=TEXT_SECONDARY, linewidth=0.8,
                       linestyle='--', zorder=1)
            ax.annotate(f'K* = {k_star:g}', (k_star, 0.04),
                        xytext=(4, 0), textcoords='offset points',
                        fontsize=8, color=TEXT_SECONDARY, va='bottom')
        ax.set_xlabel('Coupling strength K')
        ax.set_ylabel('Order parameter r')
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc='lower right', fontsize=8)
    else:
        ax.text(0.5, 0.5, 'not run', ha='center', va='center',
                transform=ax.transAxes, color=TEXT_SECONDARY)

    # Panel (b): Global coupling recovery.
    ax = axes[1]
    ax.set_title('(b) Recovering global coupling K')
    if 'coupling' in results:
        cp = results['coupling']
        k_true = cp['k_true']
        ax.axhline(k_true, color=TEXT_SECONDARY, linewidth=0.9,
                   linestyle='--', label=f'True K* = {k_true:g}', zorder=1)
        for i, run in enumerate(cp['runs']):
            color = palette[i % len(palette)]
            xs = list(range(len(run['k_history'])))
            ax.plot(xs, run['k_history'], color=color, linewidth=1.5,
                    label=f'σ = {run["noise"]:g}')
        ax.set_xlabel('Adam iteration')
        ax.set_ylabel('Estimated coupling K')
        ax.set_xlim(0, cp['iters'])
        ax.legend(loc='best', fontsize=8)
    else:
        ax.text(0.5, 0.5, 'not run', ha='center', va='center',
                transform=ax.transAxes, color=TEXT_SECONDARY)

    # Panel (c): Edge weight recovery + loss curve inset.
    ax = axes[2]
    ax.set_title('(c) Recovering edge weights')
    if 'weights' in results:
        wt = results['weights']
        w_true, w_fit = wt['w_true'], wt['w_fit']
        color = SERIES['kuramoto'][0]
        lo = min(min(w_true), min(w_fit))
        hi = max(max(w_true), max(w_fit))
        pad = 0.08 * max(hi - lo, 0.1)
        lims = (max(0.0, lo - pad), hi + pad)

        ax.plot(lims, lims, color=TEXT_SECONDARY, linewidth=0.8,
                linestyle='--', zorder=1)
        ax.scatter(w_true, w_fit, s=22, color=color, edgecolors='white',
                   linewidths=0.5, alpha=0.9, zorder=3)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.grid(axis='x')
        ax.set_xlabel('True edge weight')
        ax.set_ylabel('Fitted edge weight')
        ax.text(0.05, 0.94,
                f'r = {wt["pearson"]:.4f}\n'
                f'rel. L2 = {100 * wt["rel_l2_error"]:.2f}%',
                transform=ax.transAxes, va='top', fontsize=8, color=TEXT)

        # Inset: log-scale loss curve in the open lower-right corner.
        loss_curve = [max(v, 1e-16) for v in wt['loss_history']]
        if loss_curve:
            inset = ax.inset_axes([0.58, 0.13, 0.39, 0.30])
            inset.semilogy(range(1, len(loss_curve) + 1), loss_curve,
                           color=color, linewidth=1.1)
            inset.set_title('Loss', fontsize=7.5, loc='left', pad=2,
                            color=TEXT)
            inset.set_xlabel('iter', fontsize=7, labelpad=1)
            inset.tick_params(labelsize=6.5, length=2)
            inset.grid(True, axis='y', color=GRID, linewidth=0.5)
            inset.spines['top'].set_visible(False)
            inset.spines['right'].set_visible(False)
    else:
        ax.text(0.5, 0.5, 'not run', ha='center', va='center',
                transform=ax.transAxes, color=TEXT_SECONDARY)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f'\nwrote {fig_path}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Differentiable Kuramoto simulation and system '
        'identification with KuramotoConv.')
    parser.add_argument('--parts', nargs='+', default=PART_NAMES,
                        choices=PART_NAMES)
    parser.add_argument('--out', type=str, required=True,
                        help='Output JSON path.')
    parser.add_argument('--fig', type=str, default=None,
                        help='Output PNG figure path (1 x 3 panel layout).')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--noise', type=float, nargs='+',
                        default=DEFAULT_NOISE,
                        help='Gaussian phase noise std(s) for part coupling.')
    parser.add_argument('--k_values', type=float, nargs='+',
                        default=DEFAULT_K_VALUES,
                        help='Coupling sweep for part transition.')
    parser.add_argument('--k_true', type=float, default=0.5,
                        help='Ground-truth K* for part coupling.')
    parser.add_argument('--k_init', type=float, default=0.1,
                        help='Initial guess for K in part coupling.')
    parser.add_argument('--sim_time', type=float, default=40.0,
                        help='Integration time for part transition.')
    parser.add_argument('--iters_k', type=int, default=80,
                        help='Adam iterations for part coupling.')
    parser.add_argument('--iters_w', type=int, default=200,
                        help='Adam iterations for part weights.')
    parser.add_argument('--cpu_threads', type=int, default=4,
                        help='PyTorch CPU thread count.')
    parser.add_argument('--plot_only', action='store_true',
                        help='Redraw --fig from an existing --out JSON.')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.plot_only:
        with open(args.out) as f:
            results = json.load(f)
        print_summary(results)
        if args.fig is not None:
            plot_figure(results, args.fig)
        return

    torch.set_num_threads(args.cpu_threads)
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    results = dict(
        config=dict(
            seed=args.seed,
            dtype='float64',
            device='cpu',
            cpu_threads=args.cpu_threads,
            k_true=args.k_true,
            k_init=args.k_init,
            noise=list(args.noise),
        ))

    runners = dict(
        transition=run_transition,
        coupling=run_coupling,
        weights=run_weights,
    )
    for part in args.parts:
        results[part] = runners[part](args)
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=1)

    print_summary(results)
    if args.fig is not None:
        plot_figure(results, args.fig)


if __name__ == '__main__':
    main()
