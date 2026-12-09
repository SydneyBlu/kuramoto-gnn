"""Held-out Kuramoto trajectory prediction with an independent solver.

Evaluates system identification with `KuramotoConv` (`attention=False`,
float64, CPU) on held-out initial conditions and time extrapolation, using
ground-truth trajectories generated independently via NumPy + SciPy DOP853
(without `KuramotoConv` or `torchdiffeq`).

Two identification tasks (`--tasks`):
* `global`: recover scalar coupling K* and natural frequencies omega_i
  jointly on a 0/1 graph topology.
* `edges`: recover symmetric undirected edge weights a_uv* = K* u_uv
  (u_uv ~ Uniform(0.5, 1.5), softplus parametrization, tied across both
  directions) and natural frequencies omega_i jointly.

Four prediction methods are compared under two test-start evaluations:
* Noisy start (main record): roll out from the noisy observed initial
  phases ``x0_test + sigma * eps_test0`` (the realistic deployment setting,
  where sensitivity to initial conditions causes initial-state noise to
  dominate at ``sigma > 0``).
* Clean start (``clean_start``): roll out from the noise-free initial phases
  ``x0_test`` reusing the same fitted parameters and integrator, isolating the
  error from the fitted parameters (the oracle's clean-start error is only the
  discretization error of RK4 at ``h_fit`` vs. DOP853).

Methods:
* `gradient`: `KuramotoConv` (RK4, step `h_fit`) trained by multiple shooting.
* `regression`: closed-form least squares on finite-difference velocities
  (Tokuda et al., PRL 2007), integrated forward with DOP853.
* `uncoupled`: free-running oscillators using mean finite-difference omega.
* `oracle`: true parameters integrated with `KuramotoConv` at step `h_fit`.

Usage (from the repository root):
    python benchmark/kuramoto_gnn/trajectory_prediction.py --quick \
        --out benchmark/kuramoto_gnn/results/traj/quick.json \
        --fig benchmark/kuramoto_gnn/results/traj/quick.png

    python benchmark/kuramoto_gnn/trajectory_prediction.py \
        --out benchmark/kuramoto_gnn/results/traj/results.json \
        --fig benchmark/kuramoto_gnn/results/traj/trajectory_prediction.png
"""
import argparse
import json
import math
import os
import os.path as osp
import statistics
import time

import numpy as np
from scipy.integrate import solve_ivp
import torch
import torch.nn.functional as F

from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.datasets import KarateClub
from torch_geometric.utils import (
    erdos_renyi_graph,
    stochastic_blockmodel_graph,
)

from common import seed_everything
from plot_style import SERIES, TEXT_SECONDARY, setup
from system_identification import (
    batch_graph,
    canonical_undirected_edges,
    order_parameter,
    pearson_corr,
    relative_l2,
    safe_rk4_step,
)

GRAPH_NAMES = ['er', 'sbm', 'karate']
TASK_NAMES = ['global', 'edges']
METHOD_NAMES = ['gradient', 'regression', 'uncoupled', 'oracle']
DEFAULT_SEEDS = [0, 1, 2, 3, 4]
DEFAULT_NOISE = [0.0, 0.05, 0.1, 0.2]

GRAPH_LABELS = {
    'er': 'Erdős–Rényi (N=50)',
    'sbm': 'SBM (N=50)',
    'karate': 'KarateClub (N=34)',
}
TASK_LABELS = {
    'global': 'Global coupling K',
    'edges': 'Edge weights a_uv',
}
METHOD_STYLES = {
    'gradient': (SERIES['kuramoto'][0], 'o', '-', 'Gradient (KuramotoConv)'),
    'regression': (SERIES['diffusion'][0], 'D', '-', 'Regression (lstsq)'),
    'uncoupled': (SERIES['gcn'][0], '^', '-', 'Uncoupled'),
    'oracle': (SERIES['antisymmetric'][0], 's', '--', 'Oracle (RK4)'),
}

TRUTH_SOLVER_INFO = dict(
    method='DOP853',
    rtol=1e-10,
    atol=1e-12,
    rhs_formulation='cos(x) * (A @ sin(x)) - sin(x) * (A @ cos(x))',
    phase_wrapping=False,
)
REGRESSION_INFO = dict(
    method='numpy.linalg.lstsq',
    midpoint='0.5 * (x(t) + x(t + dt))',
    velocity='(x(t + dt) - x(t)) / dt',
    clamping=('Negative fitted weights are clamped at 0 only for trajectory '
              'prediction; parameter error metrics use unclamped estimates.'),
)


def sample_connected_graph(graph_name):
    r"""Returns :obj:`(num_nodes, edge_index)` for the requested graph family,
    resampling random graphs until no node is isolated."""
    if graph_name == 'karate':
        data = KarateClub()[0]
        return data.num_nodes, data.edge_index

    if graph_name == 'er':
        num_nodes = 50

        def make_graph():
            return erdos_renyi_graph(num_nodes, 0.1, directed=False)
    elif graph_name == 'sbm':
        num_nodes = 50
        sizes = [25, 25]
        probs = [[0.2, 0.02], [0.02, 0.2]]

        def make_graph():
            return stochastic_blockmodel_graph(sizes, probs, directed=False)
    else:
        raise ValueError(f'Unknown graph family: {graph_name!r}')

    while True:
        edge_index = make_graph()
        deg = torch.bincount(edge_index[1], minlength=num_nodes)
        if int(deg.min().item()) > 0:
            return num_nodes, edge_index


def build_dense_adj(num_nodes, u_np, v_np, weights_np):
    r"""Builds the dense symmetric weighted adjacency matrix."""
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    adj[u_np, v_np] = weights_np
    adj[v_np, u_np] = weights_np
    return adj


def build_time_grid(total_time, obs_dt):
    r"""Returns :obj:`(num_steps, t_eval)` for an evenly spaced time grid."""
    num_steps = round(total_time / obs_dt)
    if num_steps < 1 or abs(num_steps * obs_dt - total_time) > 1e-9:
        raise ValueError(
            f'Total time {total_time} must be a positive integer multiple '
            f'of obs_dt {obs_dt}')
    t_eval = np.linspace(0.0, num_steps * obs_dt, num_steps + 1,
                         dtype=np.float64)
    return num_steps, t_eval


def integrate_dop853(adj_matrix, omega, x0_batch, t_eval):
    r"""Integrates the Kuramoto ODE in NumPy using SciPy's DOP853 solver.

    Evaluates the coupling term via the identity
    ``sum_j A_ij sin(x_j - x_i) = cos(x_i) (A sin x)_i - sin(x_i) (A cos x)_i``
    without phase wrapping.
    """
    t_span = (float(t_eval[0]), float(t_eval[-1]))

    def rhs(_t, x):
        sin_x = np.sin(x)
        cos_x = np.cos(x)
        return (omega + cos_x * (adj_matrix @ sin_x)
                - sin_x * (adj_matrix @ cos_x))

    trajs = []
    for x0 in x0_batch:
        sol = solve_ivp(rhs, t_span, x0, method='DOP853', t_eval=t_eval,
                        rtol=1e-10, atol=1e-12)
        if not sol.success:
            raise RuntimeError(f'DOP853 integration failed: {sol.message}')
        trajs.append(sol.y.T)
    return np.stack(trajs, axis=0)


def generate_seed_instance(graph_name, seed, args, num_train_steps):
    r"""Draws the graph, natural frequencies, edge multipliers, initial
    phases, and unit-normal observation noise for one ``(graph, seed)``."""
    seed_everything(seed)
    num_nodes, raw_ei = sample_connected_graph(graph_name)
    u, v, sym_ei = canonical_undirected_edges(raw_ei)
    if sym_ei.size(1) != raw_ei.size(1):
        raise ValueError(
            f'Expected undirected graph without self-loops for {graph_name}')
    num_undir = u.size(0)

    omega_true = torch.randn(num_nodes, dtype=torch.float64).numpy()
    u_uv = (0.5 + torch.rand(num_undir, dtype=torch.float64)).numpy()
    x0_train = (2.0 * math.pi * torch.rand(
        args.num_train, num_nodes, dtype=torch.float64)).numpy()
    x0_test = (2.0 * math.pi * torch.rand(
        args.num_test, num_nodes, dtype=torch.float64)).numpy()
    eps_train = torch.randn(
        args.num_train, num_train_steps + 1, num_nodes,
        dtype=torch.float64).numpy()
    eps_test0 = torch.randn(args.num_test, num_nodes,
                            dtype=torch.float64).numpy()

    u_np = u.numpy()
    v_np = v.numpy()
    adj_bin = build_dense_adj(num_nodes, u_np, v_np,
                              np.ones(num_undir, dtype=np.float64))

    return dict(
        graph=graph_name,
        seed=seed,
        num_nodes=num_nodes,
        num_undir=num_undir,
        u=u,
        v=v,
        u_np=u_np,
        v_np=v_np,
        sym_ei=sym_ei,
        adj_bin=adj_bin,
        omega_true=omega_true,
        u_uv=u_uv,
        x0_train=x0_train,
        x0_test=x0_test,
        eps_train=eps_train,
        eps_test0=eps_test0,
    )


def make_task_truth(instance, task, k_true, t_train, t_test):
    r"""Builds true weights and DOP853 ground-truth trajectories for a task."""
    num_nodes = instance['num_nodes']
    num_undir = instance['num_undir']
    if task == 'global':
        w_true = np.full(num_undir, k_true, dtype=np.float64)
    elif task == 'edges':
        w_true = k_true * instance['u_uv']
    else:
        raise ValueError(f'Unknown task: {task!r}')

    adj_true = build_dense_adj(num_nodes, instance['u_np'], instance['v_np'],
                               w_true)
    x_train_true = integrate_dop853(adj_true, instance['omega_true'],
                                    instance['x0_train'], t_train)
    x_test_true = integrate_dop853(adj_true, instance['omega_true'],
                                   instance['x0_test'], t_test)
    r_test_true = order_parameter_trajectory(x_test_true)

    return dict(
        w_true=w_true,
        adj_true=adj_true,
        x_train_true=x_train_true,
        x_test_true=x_test_true,
        r_test_true=r_test_true,
    )


def compute_h_fit(task, sym_ei, num_nodes, k_true, adj_true, obs_dt,
                  fit_step):
    r"""Selects the RK4 step size for `KuramotoConv` via `safe_rk4_step`."""
    if task == 'global':
        deg = torch.bincount(sym_ei[1], minlength=num_nodes)
        max_deg = int(deg.max().item())
        return safe_rk4_step(obs_dt, fit_step, abs(k_true), max_deg)
    max_weighted_deg = float(adj_true.sum(axis=1).max())
    return safe_rk4_step(obs_dt, fit_step, 1.0, max_weighted_deg)


def estimate_mean_velocity(x_train_obs, obs_dt):
    r"""Mean finite-difference phase velocity per node across training data."""
    vel = (x_train_obs[:, 1:, :] - x_train_obs[:, :-1, :]) / obs_dt
    return vel.mean(axis=(0, 1))


def fit_gradient(task, sym_ei, num_undir, num_nodes, x_train_obs, obs_dt,
                 h_fit, window, iters, lr):
    r"""Fits coupling parameters and omega via multiple shooting through
    chained `KuramotoConv` RK4 steps."""
    omega_init = estimate_mean_velocity(x_train_obs, obs_dt)
    omega_est = torch.tensor(omega_init, dtype=torch.float64).view(
        num_nodes, 1).requires_grad_(True)

    if task == 'global':
        k_est = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
        params = [k_est, omega_est]
    else:
        raw_init = math.log(math.expm1(0.1))
        raw_w = torch.full((num_undir, ), raw_init, dtype=torch.float64,
                           requires_grad=True)
        params = [raw_w, omega_est]

    num_traj, num_times, _ = x_train_obs.shape
    m_train = num_times - 1
    eff_window = min(window, m_train)
    num_win = m_train - eff_window + 1
    total_copies = num_traj * num_win

    x_obs_t = torch.tensor(x_train_obs, dtype=torch.float64)
    x0_win = x_obs_t[:, :num_win, :].reshape(total_copies * num_nodes, 1)
    targets = [
        x_obs_t[:, step:num_win + step, :].reshape(
            total_copies * num_nodes, 1)
        for step in range(1, eff_window + 1)
    ]

    batch_ei = batch_graph(sym_ei, num_nodes, total_copies)
    batch_ones = torch.ones(batch_ei.size(1), dtype=torch.float64)
    conv = KuramotoConv(1, coupling=1.0, time=obs_dt, attention=False,
                        method='rk4', step_size=h_fit)

    optimizer = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, iters), eta_min=1e-4)

    t0 = time.perf_counter()
    final_loss = float('nan')
    for _ in range(iters):
        optimizer.zero_grad()
        if task == 'global':
            edge_weight = k_est * batch_ones
        else:
            w_undir = F.softplus(raw_w)
            edge_weight = torch.cat([w_undir, w_undir], dim=0).repeat(
                total_copies)
        omega_batch = omega_est.repeat(total_copies, 1)

        x = x0_win
        loss = x0_win.new_zeros(())
        for target in targets:
            x = conv(x, batch_ei, edge_weight, omega=omega_batch)
            loss = loss + (1.0 - torch.cos(x - target)).mean()
        loss = loss / eff_window
        loss.backward()
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.item())
    wall_sec = time.perf_counter() - t0

    omega_hat = omega_est.detach().view(-1).numpy()
    if task == 'global':
        k_hat = float(k_est.detach().item())
        w_hat = None
        edge_weight_single = torch.full((sym_ei.size(1), ), k_hat,
                                        dtype=torch.float64)
    else:
        k_hat = None
        w_undir_fit = F.softplus(raw_w).detach()
        w_hat = w_undir_fit.numpy()
        edge_weight_single = torch.cat([w_undir_fit, w_undir_fit], dim=0)

    return dict(
        omega_hat=omega_hat,
        k_hat=k_hat,
        w_hat=w_hat,
        edge_weight_single=edge_weight_single,
        omega_tensor=omega_est.detach().view(num_nodes, 1),
        final_loss=final_loss,
        wall_sec=wall_sec,
    )


def fit_regression(task, num_nodes, u_np, v_np, adj_bin, x_train_obs, obs_dt):
    r"""Fits coupling parameters and omega in closed form via
    ``numpy.linalg.lstsq`` on midpoint finite-difference velocities."""
    t0 = time.perf_counter()
    x0 = x_train_obs[:, :-1, :].reshape(-1, num_nodes)
    x1 = x_train_obs[:, 1:, :].reshape(-1, num_nodes)
    x_mid = 0.5 * (x0 + x1)
    vel = (x1 - x0) / obs_dt
    num_samples = x_mid.shape[0]
    node_idx = np.arange(num_nodes)

    if task == 'global':
        sin_m = np.sin(x_mid)
        cos_m = np.cos(x_mid)
        phi = cos_m * (sin_m @ adj_bin.T) - sin_m * (cos_m @ adj_bin.T)
        design = np.zeros((num_samples, num_nodes, num_nodes + 1),
                          dtype=np.float64)
        design[:, node_idx, node_idx] = 1.0
        design[:, :, num_nodes] = phi
        design_2d = design.reshape(num_samples * num_nodes, num_nodes + 1)
    else:
        num_undir = len(u_np)
        design = np.zeros((num_samples, num_nodes, num_nodes + num_undir),
                          dtype=np.float64)
        design[:, node_idx, node_idx] = 1.0
        edge_diff = np.sin(x_mid[:, v_np] - x_mid[:, u_np])
        edge_idx = np.arange(num_undir)
        design[:, u_np, num_nodes + edge_idx] = edge_diff
        design[:, v_np, num_nodes + edge_idx] = -edge_diff
        design_2d = design.reshape(num_samples * num_nodes,
                                   num_nodes + num_undir)

    theta, _, _, _ = np.linalg.lstsq(design_2d, vel.reshape(-1), rcond=None)
    wall_sec = time.perf_counter() - t0

    omega_hat = theta[:num_nodes]
    if task == 'global':
        k_hat = float(theta[num_nodes])
        w_hat = None
        num_clamped = int(k_hat < 0.0)
        k_pred = max(k_hat, 0.0)
        adj_pred = k_pred * adj_bin
    else:
        k_hat = None
        w_hat = theta[num_nodes:]
        num_clamped = int(np.sum(w_hat < 0.0))
        w_pred = np.maximum(w_hat, 0.0)
        adj_pred = build_dense_adj(num_nodes, u_np, v_np, w_pred)

    return dict(
        omega_hat=omega_hat,
        k_hat=k_hat,
        w_hat=w_hat,
        adj_pred=adj_pred,
        num_clamped=num_clamped,
        wall_sec=wall_sec,
    )


@torch.no_grad()
def predict_kuramoto_conv(x0_test_obs, sym_ei, edge_weight_single, omega,
                          num_nodes, obs_dt, h_fit, num_test_steps):
    r"""Rolls out test trajectories with `KuramotoConv` RK4 at step `h_fit`."""
    num_test = x0_test_obs.shape[0]
    batch_ei = batch_graph(sym_ei, num_nodes, num_test)
    edge_weight = edge_weight_single.repeat(num_test)
    omega_batch = omega.view(num_nodes, 1).repeat(num_test, 1)
    conv = KuramotoConv(1, coupling=1.0, time=obs_dt, attention=False,
                        method='rk4', step_size=h_fit)

    x = torch.tensor(x0_test_obs, dtype=torch.float64).view(
        num_test * num_nodes, 1)
    states = [x.view(num_test, num_nodes).clone()]
    for _ in range(num_test_steps):
        x = conv(x, batch_ei, edge_weight, omega=omega_batch)
        states.append(x.view(num_test, num_nodes).clone())
    return torch.stack(states, dim=1).numpy()


def predict_uncoupled(x0_test_obs, omega_hat, t_test):
    r"""Rolls out free-running oscillators x_i(t) = x_i(0) + omega_hat_i t."""
    return (x0_test_obs[:, None, :]
            + t_test[None, :, None] * omega_hat[None, None, :])


def order_parameter_trajectory(x_traj_np):
    r"""Computes ``r(t) = |mean_j exp(i x_j(t))|`` using
    ``system_identification.order_parameter``."""
    x_t = torch.as_tensor(x_traj_np, dtype=torch.float64)
    num_traj, num_times, _ = x_t.shape
    r_vals = np.empty((num_traj, num_times), dtype=np.float64)
    for b in range(num_traj):
        for t in range(num_times):
            r_vals[b, t] = order_parameter(x_t[b, t])
    return r_vals


def evaluate_prediction(pred, truth, r_truth, num_train_steps):
    r"""Computes interpolation/extrapolation phase error, order parameter MAE,
    and per-time-step error curve."""
    err = 1.0 - np.cos(pred - truth)
    error_vs_time = err.mean(axis=(0, 2)).tolist()
    interp_error = float(err[:, 1:num_train_steps + 1, :].mean())

    r_pred = order_parameter_trajectory(pred)
    r_abs_err = np.abs(r_pred - r_truth)
    interp_r_mae = float(r_abs_err[:, 1:num_train_steps + 1].mean())

    has_extrap = pred.shape[1] > num_train_steps + 1
    extrap_error = (float(err[:, num_train_steps + 1:, :].mean())
                    if has_extrap else None)
    extrap_r_mae = (float(r_abs_err[:, num_train_steps + 1:].mean())
                    if has_extrap else None)

    return dict(
        interp_error=interp_error,
        extrap_error=extrap_error,
        interp_r_mae=interp_r_mae,
        extrap_r_mae=extrap_r_mae,
        error_vs_time=error_vs_time,
    )


def compute_param_errors(task, omega_hat, omega_true, k_hat=None, k_true=None,
                         w_hat=None, w_true=None):
    r"""Computes parameter recovery errors using `relative_l2` and
    `pearson_corr`."""
    omega_rel_l2 = relative_l2(
        torch.as_tensor(omega_hat, dtype=torch.float64),
        torch.as_tensor(omega_true, dtype=torch.float64),
    )
    out = dict(
        omega_rel_l2=omega_rel_l2,
        k_rel_error=None,
        w_rel_l2=None,
        w_pearson=None,
    )
    if task == 'global' and k_hat is not None and k_true is not None:
        out['k_rel_error'] = (abs(k_hat - k_true) / abs(k_true)
                              if k_true != 0.0 else None)
    elif task == 'edges' and w_hat is not None and w_true is not None:
        w_hat_t = torch.as_tensor(w_hat, dtype=torch.float64)
        w_true_t = torch.as_tensor(w_true, dtype=torch.float64)
        out['w_rel_l2'] = relative_l2(w_hat_t, w_true_t)
        out['w_pearson'] = pearson_corr(w_hat_t, w_true_t)
    return out


def run_sanity_checks(args, t_train, t_test, num_train_steps, num_test_steps,
                      existing_checks, cached_seed0):
    r"""Runs built-in sanity checks (a) DOP853 vs oracle RK4 on noiseless
    initial phases for seed 0, and (b) noiseless regression recovery."""
    checks = dict(
        solver_discrepancy=dict(existing_checks.get('solver_discrepancy', {})),
        regression_noiseless=dict(
            existing_checks.get('regression_noiseless', {})),
    )

    for graph_name in args.graphs:
        sd_graph = checks['solver_discrepancy'].setdefault(graph_name, {})
        rg_graph = checks['regression_noiseless'].setdefault(graph_name, {})
        missing = [
            t for t in args.tasks if t not in sd_graph or t not in rg_graph
        ]
        if not missing:
            continue

        if graph_name in cached_seed0:
            inst, truth_map = cached_seed0[graph_name]
        else:
            inst = generate_seed_instance(graph_name, 0, args, num_train_steps)
            truth_map = {}

        for task in missing:
            if task not in truth_map:
                truth_map[task] = make_task_truth(
                    inst, task, args.k_true, t_train, t_test)
            tt = truth_map[task]
            h_fit = compute_h_fit(task, inst['sym_ei'], inst['num_nodes'],
                                  args.k_true, tt['adj_true'], args.obs_dt,
                                  args.fit_step)

            if task not in sd_graph:
                w_true_t = torch.tensor(tt['w_true'], dtype=torch.float64)
                ew_true = torch.cat([w_true_t, w_true_t], dim=0)
                omega_t = torch.tensor(inst['omega_true'], dtype=torch.float64)
                x_rk4 = predict_kuramoto_conv(
                    inst['x0_test'], inst['sym_ei'], ew_true, omega_t,
                    inst['num_nodes'], args.obs_dt, h_fit, num_test_steps)
                max_diff = float(np.max(np.abs(x_rk4 - tt['x_test_true'])))
                sd_graph[task] = dict(
                    seed=0,
                    h_fit=h_fit,
                    max_phase_diff=max_diff,
                )

            if task not in rg_graph:
                reg = fit_regression(
                    task, inst['num_nodes'], inst['u_np'], inst['v_np'],
                    inst['adj_bin'], tt['x_train_true'], args.obs_dt)
                perr = compute_param_errors(
                    task, reg['omega_hat'], inst['omega_true'],
                    k_hat=reg['k_hat'], k_true=args.k_true,
                    w_hat=reg['w_hat'], w_true=tt['w_true'])
                rg_graph[task] = dict(
                    seed=0,
                    num_clamped=reg['num_clamped'],
                    **perr,
                )

    return checks


def aggregate_scalar(values):
    r"""Returns mean, sample std, min, max for a list of non-None numbers."""
    vals = [float(v) for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return None
    return dict(
        mean=statistics.mean(vals),
        std=statistics.stdev(vals) if len(vals) > 1 else 0.0,
        min=min(vals),
        max=max(vals),
        n=len(vals),
    )


def _aggregate_error_curves(curve_lists):
    r"""Aggregates per-seed error-vs-time curves into mean, std, min, max."""
    curves = np.asarray(curve_lists, dtype=np.float64)
    n_seeds = curves.shape[0]
    std_curve = (np.std(curves, axis=0, ddof=1)
                 if n_seeds > 1 else np.zeros(curves.shape[1]))
    return dict(
        mean=curves.mean(axis=0).tolist(),
        std=std_curve.tolist(),
        min=curves.min(axis=0).tolist(),
        max=curves.max(axis=0).tolist(),
    )


def summarize_records(records):
    r"""Aggregates per-seed records by ``(graph, task, noise, method)``."""
    grouped = {}
    for rec in records:
        noise_key = f'{rec["noise"]:g}'
        for method, mdata in rec['methods'].items():
            key = (rec['graph'], rec['task'], noise_key, method)
            grouped.setdefault(key, []).append(mdata)

    eval_scalar_keys = [
        'interp_error', 'extrap_error', 'interp_r_mae', 'extrap_r_mae',
    ]
    scalar_keys = eval_scalar_keys + [
        'omega_rel_l2', 'k_rel_error', 'w_rel_l2', 'w_pearson',
        'final_loss', 'wall_sec',
    ]
    summary = {}
    for (graph, task, noise_key, method), items in grouped.items():
        g_dict = summary.setdefault(graph, {})
        t_dict = g_dict.setdefault(task, {})
        n_dict = t_dict.setdefault(noise_key, {})

        entry = {}
        for sk in scalar_keys:
            agg = aggregate_scalar([it.get(sk) for it in items])
            if agg is not None:
                entry[sk] = agg

        curves = [it['error_vs_time'] for it in items if 'error_vs_time' in it]
        if curves:
            entry['error_vs_time'] = _aggregate_error_curves(curves)

        clean_items = [
            it['clean_start'] for it in items
            if isinstance(it.get('clean_start'), dict)
        ]
        if clean_items:
            clean_entry = {}
            for sk in eval_scalar_keys:
                agg = aggregate_scalar([c.get(sk) for c in clean_items])
                if agg is not None:
                    clean_entry[sk] = agg
            clean_curves = [
                c['error_vs_time'] for c in clean_items
                if 'error_vs_time' in c
            ]
            if clean_curves:
                clean_entry['error_vs_time'] = _aggregate_error_curves(
                    clean_curves)
            if clean_entry:
                entry['clean_start'] = clean_entry

        n_dict[method] = entry
    return summary


def save_json(results, out_path):
    r"""Writes JSON atomically via a temporary file."""
    out_dir = osp.dirname(osp.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = out_path + '.tmp'
    with open(tmp_path, 'w') as f:
        json.dump(results, f, indent=1)
    os.replace(tmp_path, out_path)


def run_single_entry(instance, truth_task, task, sigma, h_fit, args,
                     t_test, num_train_steps, num_test_steps):
    r"""Runs all four methods for one ``(graph, task, noise, seed)``."""
    num_nodes = instance['num_nodes']
    num_undir = instance['num_undir']
    sym_ei = instance['sym_ei']
    omega_true = instance['omega_true']
    w_true = truth_task['w_true']
    x_train_true = truth_task['x_train_true']
    x_test_true = truth_task['x_test_true']
    r_test_true = truth_task['r_test_true']

    x_train_obs = x_train_true + sigma * instance['eps_train']
    x0_test_clean = instance['x0_test']
    x0_test_obs = x0_test_clean + sigma * instance['eps_test0']

    methods_out = {}

    # 1. Gradient (KuramotoConv + multiple shooting).
    grad_fit = fit_gradient(
        task, sym_ei, num_undir, num_nodes, x_train_obs, args.obs_dt,
        h_fit, args.window, args.iters, args.lr)
    pred_grad = predict_kuramoto_conv(
        x0_test_obs, sym_ei, grad_fit['edge_weight_single'],
        grad_fit['omega_tensor'], num_nodes, args.obs_dt, h_fit,
        num_test_steps)
    grad_metrics = evaluate_prediction(pred_grad, x_test_true, r_test_true,
                                       num_train_steps)
    pred_grad_clean = predict_kuramoto_conv(
        x0_test_clean, sym_ei, grad_fit['edge_weight_single'],
        grad_fit['omega_tensor'], num_nodes, args.obs_dt, h_fit,
        num_test_steps)
    grad_clean = evaluate_prediction(pred_grad_clean, x_test_true,
                                     r_test_true, num_train_steps)
    grad_perr = compute_param_errors(
        task, grad_fit['omega_hat'], omega_true,
        k_hat=grad_fit['k_hat'], k_true=args.k_true,
        w_hat=grad_fit['w_hat'], w_true=w_true)
    methods_out['gradient'] = dict(
        **grad_metrics,
        clean_start=grad_clean,
        **grad_perr,
        omega_hat=grad_fit['omega_hat'].tolist(),
        k_hat=grad_fit['k_hat'],
        w_hat=(grad_fit['w_hat'].tolist()
               if grad_fit['w_hat'] is not None else None),
        final_loss=grad_fit['final_loss'],
        wall_sec=grad_fit['wall_sec'],
    )

    # 2. Regression (closed-form least squares + DOP853 rollout).
    reg_fit = fit_regression(
        task, num_nodes, instance['u_np'], instance['v_np'],
        instance['adj_bin'], x_train_obs, args.obs_dt)
    t0_reg_pred = time.perf_counter()
    pred_reg = integrate_dop853(
        reg_fit['adj_pred'], reg_fit['omega_hat'], x0_test_obs, t_test)
    reg_pred_sec = time.perf_counter() - t0_reg_pred
    reg_metrics = evaluate_prediction(pred_reg, x_test_true, r_test_true,
                                      num_train_steps)
    pred_reg_clean = integrate_dop853(
        reg_fit['adj_pred'], reg_fit['omega_hat'], x0_test_clean, t_test)
    reg_clean = evaluate_prediction(pred_reg_clean, x_test_true, r_test_true,
                                    num_train_steps)
    reg_perr = compute_param_errors(
        task, reg_fit['omega_hat'], omega_true,
        k_hat=reg_fit['k_hat'], k_true=args.k_true,
        w_hat=reg_fit['w_hat'], w_true=w_true)
    methods_out['regression'] = dict(
        **reg_metrics,
        clean_start=reg_clean,
        **reg_perr,
        omega_hat=reg_fit['omega_hat'].tolist(),
        k_hat=reg_fit['k_hat'],
        w_hat=(reg_fit['w_hat'].tolist()
               if reg_fit['w_hat'] is not None else None),
        num_clamped_weights=reg_fit['num_clamped'],
        wall_sec=reg_fit['wall_sec'],
        pred_wall_sec=reg_pred_sec,
    )

    # 3. Uncoupled null model.
    t0_unc = time.perf_counter()
    omega_unc = estimate_mean_velocity(x_train_obs, args.obs_dt)
    pred_unc = predict_uncoupled(x0_test_obs, omega_unc, t_test)
    unc_sec = time.perf_counter() - t0_unc
    unc_metrics = evaluate_prediction(pred_unc, x_test_true, r_test_true,
                                      num_train_steps)
    pred_unc_clean = predict_uncoupled(x0_test_clean, omega_unc, t_test)
    unc_clean = evaluate_prediction(pred_unc_clean, x_test_true, r_test_true,
                                    num_train_steps)
    unc_perr = compute_param_errors(task, omega_unc, omega_true)
    methods_out['uncoupled'] = dict(
        **unc_metrics,
        clean_start=unc_clean,
        **unc_perr,
        omega_hat=omega_unc.tolist(),
        wall_sec=unc_sec,
    )

    # 4. Oracle (true parameters, KuramotoConv RK4 at h_fit).
    t0_orc = time.perf_counter()
    w_true_t = torch.tensor(w_true, dtype=torch.float64)
    ew_true = torch.cat([w_true_t, w_true_t], dim=0)
    omega_true_t = torch.tensor(omega_true, dtype=torch.float64)
    pred_orc = predict_kuramoto_conv(
        x0_test_obs, sym_ei, ew_true, omega_true_t, num_nodes, args.obs_dt,
        h_fit, num_test_steps)
    orc_sec = time.perf_counter() - t0_orc
    orc_metrics = evaluate_prediction(pred_orc, x_test_true, r_test_true,
                                      num_train_steps)
    pred_orc_clean = predict_kuramoto_conv(
        x0_test_clean, sym_ei, ew_true, omega_true_t, num_nodes, args.obs_dt,
        h_fit, num_test_steps)
    orc_clean = evaluate_prediction(pred_orc_clean, x_test_true, r_test_true,
                                    num_train_steps)
    methods_out['oracle'] = dict(
        **orc_metrics,
        clean_start=orc_clean,
        omega_rel_l2=None,
        k_rel_error=None,
        w_rel_l2=None,
        w_pearson=None,
        wall_sec=orc_sec,
    )

    return dict(
        graph=instance['graph'],
        task=task,
        noise=float(sigma),
        seed=int(instance['seed']),
        num_nodes=num_nodes,
        num_undirected_edges=num_undir,
        h_fit=h_fit,
        methods=methods_out,
    )


def _fmt_stat(stat, scale=1.0, fmt='.4f'):
    if stat is None:
        return '   n/a   '
    m = stat['mean'] * scale
    s = stat['std'] * scale
    return f'{m:{fmt}}±{s:{fmt}}'


def print_sanity_checks(checks):
    r"""Prints sanity checks (a) and (b)."""
    print('\n=== Sanity Checks ===')
    sd = checks.get('solver_discrepancy', {})
    if sd:
        print('(a) Max |x_RK4 - x_DOP853| from noiseless x0 (seed 0, '
              '[0, test_time]):')
        for graph, tmap in sd.items():
            for task, info in tmap.items():
                print(f'  {graph:6s} / {task:6s} (h_fit={info["h_fit"]:.4g}): '
                      f'max diff = {info["max_phase_diff"]:.3e}')

    rg = checks.get('regression_noiseless', {})
    if rg:
        print('(b) Regression parameter errors at noise = 0 (seed 0):')
        for graph, tmap in rg.items():
            for task, info in tmap.items():
                om = info.get('omega_rel_l2')
                om_str = f'{100 * om:.2f}%' if om is not None else 'n/a'
                if task == 'global':
                    ke = info.get('k_rel_error')
                    ke_str = f'{100 * ke:.2f}%' if ke is not None else 'n/a'
                    print(f'  {graph:6s} / global: K rel err = {ke_str}, '
                          f'omega rel L2 = {om_str}')
                else:
                    we = info.get('w_rel_l2')
                    wp = info.get('w_pearson')
                    we_str = f'{100 * we:.2f}%' if we is not None else 'n/a'
                    wp_str = f'{wp:.4f}' if wp is not None else 'n/a'
                    print(f'  {graph:6s} / edges : w rel L2 = {we_str}, '
                          f'r = {wp_str}, omega rel L2 = {om_str}')


def print_summary(results):
    r"""Prints a summary table across graphs, tasks, noise, and methods."""
    summary = results.get('summary', {})
    if not summary:
        return

    print('\n=== Held-Out Trajectory Prediction Summary ===')
    for graph in GRAPH_NAMES:
        if graph not in summary:
            continue
        for task in TASK_NAMES:
            if task not in summary[graph]:
                continue
            print(f'\n[{GRAPH_LABELS.get(graph, graph)} | '
                  f'{TASK_LABELS.get(task, task)}]')
            if task == 'global':
                print('noise  method      in_err(noisy)   ex_err(noisy)   '
                      'in_err(clean)   ex_err(clean)   '
                      'r_MAE(ex)  K_err(%)   om_L2(%)  wall(s)')
            else:
                print('noise  method      in_err(noisy)   ex_err(noisy)   '
                      'in_err(clean)   ex_err(clean)   '
                      'r_MAE(ex)  w_L2(%)    w_r     om_L2(%)  wall(s)')

            noise_items = sorted(summary[graph][task].items(),
                                 key=lambda kv: float(kv[0]))
            for noise_key, mdict in noise_items:
                for method in METHOD_NAMES:
                    if method not in mdict:
                        continue
                    s = mdict[method]
                    ie = _fmt_stat(s.get('interp_error'))
                    ee = _fmt_stat(s.get('extrap_error'))
                    cs = s.get('clean_start')
                    cs_dict = cs if isinstance(cs, dict) else {}
                    ie_c = _fmt_stat(cs_dict.get('interp_error'))
                    ee_c = _fmt_stat(cs_dict.get('extrap_error'))
                    rm = s.get('extrap_r_mae')
                    rm_str = f'{rm["mean"]:7.4f}' if rm else '    n/a'
                    om = s.get('omega_rel_l2')
                    om_str = f'{100 * om["mean"]:7.2f}' if om else '    n/a'
                    wt = s.get('wall_sec')
                    wt_str = f'{wt["mean"]:6.2f}' if wt else '   n/a'
                    if task == 'global':
                        ke = s.get('k_rel_error')
                        ke_str = (f'{100 * ke["mean"]:7.2f}'
                                  if ke else '    n/a')
                        print(f'{float(noise_key):5.2f}  {method:10s}  '
                              f'{ie:14s}  {ee:14s}  {ie_c:14s}  {ee_c:14s}  '
                              f'{rm_str}  {ke_str}   {om_str}   {wt_str}')
                    else:
                        we = s.get('w_rel_l2')
                        wp = s.get('w_pearson')
                        we_str = (f'{100 * we["mean"]:7.2f}'
                                  if we else '    n/a')
                        wp_str = f'{wp["mean"]:6.4f}' if wp else '   n/a'
                        print(f'{float(noise_key):5.2f}  {method:10s}  '
                              f'{ie:14s}  {ee:14s}  {ie_c:14s}  {ee_c:14s}  '
                              f'{rm_str}  {we_str}  {wp_str}  {om_str}   '
                              f'{wt_str}')


def plot_figure(results, fig_path, fig_graph, fig_noise):
    r"""Draws error-vs-time and extrapolation-error-vs-noise panels."""
    summary = results.get('summary', {})
    if not summary:
        print('No summary data available to plot.')
        return

    os.makedirs(osp.dirname(osp.abspath(fig_path)), exist_ok=True)
    plt = setup()

    cfg = results.get('config', {})
    graphs = [g for g in GRAPH_NAMES if g in summary]
    tasks = []
    for t in TASK_NAMES:
        if any(t in summary[g] for g in graphs):
            tasks.append(t)

    if fig_graph not in summary:
        fig_graph = graphs[0]
        print(f'[plot] --fig_graph not in results; using {fig_graph!r}')

    t_test = cfg.get('test_times')
    train_time = cfg.get('train_time', 4.0)

    nrows = len(tasks)
    ncols = 2 + len(graphs)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.6 * ncols, 3.1 * nrows),
                             squeeze=False)

    floor = 1e-7
    legend_handles = {}

    for r_idx, task in enumerate(tasks):
        t_dict = summary.get(fig_graph, {}).get(task, {})
        avail_noises = sorted(t_dict.keys(), key=float)
        chosen_nk = (min(avail_noises,
                         key=lambda k: abs(float(k) - fig_noise))
                     if avail_noises else None)

        # Columns 0 & 1: Clean-start and noisy-start error vs time on
        # fig_graph at fig_noise.
        for c_idx, is_clean, start_label in (
            (0, True, 'clean start'),
            (1, False, 'noisy start'),
        ):
            ax = axes[r_idx, c_idx]
            plotted = False
            if chosen_nk is not None:
                m_dict = t_dict[chosen_nk]
                for method in METHOD_NAMES:
                    if method not in m_dict:
                        continue
                    m_entry = m_dict[method]
                    if is_clean:
                        cs = m_entry.get('clean_start')
                        evt = (cs.get('error_vs_time')
                               if isinstance(cs, dict) else None)
                    else:
                        evt = m_entry.get('error_vs_time')
                    if evt is None:
                        continue
                    color, _, ls, label = METHOD_STYLES[method]
                    xs = (t_test if t_test is not None
                          else list(range(len(evt['mean']))))
                    ym = np.clip(evt['mean'], floor, None)
                    ylo = np.clip(evt['min'], floor, None)
                    yhi = np.clip(evt['max'], floor, None)
                    ax.fill_between(xs, ylo, yhi, color=color, alpha=0.14,
                                    linewidth=0)
                    line, = ax.plot(xs, ym, color=color, linestyle=ls,
                                    label=label)
                    legend_handles.setdefault(method, line)
                    plotted = True
            if plotted:
                ax.axvline(train_time, color=TEXT_SECONDARY, linewidth=0.8,
                           linestyle=':')
                ax.set_yscale('log')
            else:
                ax.text(0.5, 0.5, 'no data', ha='center', va='center',
                        transform=ax.transAxes, color=TEXT_SECONDARY)
            sigma_disp = (float(chosen_nk) if chosen_nk is not None
                          else fig_noise)
            ax.set_title(
                f'{TASK_LABELS.get(task, task)}\n'
                f'Error vs. t, {start_label} '
                f'({fig_graph}, σ={sigma_disp:g})',
                fontsize=9)
            if r_idx == nrows - 1:
                ax.set_xlabel('Time t')
            if c_idx == 0:
                ax.set_ylabel('Mean 1 - cos(pred - truth)')

        # Columns 2..: Clean-start extrapolation error vs noise per graph.
        for c_off, graph in enumerate(graphs):
            ax = axes[r_idx, 2 + c_off]
            g_tdict = summary.get(graph, {}).get(task, {})
            nkeys = sorted(g_tdict.keys(), key=float)
            xs_n = [float(k) for k in nkeys]
            plotted = False
            if nkeys:
                for method in METHOD_NAMES:
                    ys_m, ys_lo, ys_hi, xs_m = [], [], [], []
                    for nk, xv in zip(nkeys, xs_n):
                        m_entry = g_tdict[nk].get(method, {})
                        cs = m_entry.get('clean_start')
                        stat = (cs.get('extrap_error')
                                if isinstance(cs, dict) else None)
                        if stat is None:
                            continue
                        xs_m.append(xv)
                        ys_m.append(max(stat['mean'], floor))
                        ys_lo.append(max(stat['min'], floor))
                        ys_hi.append(max(stat['max'], floor))
                    if not xs_m:
                        continue
                    color, marker, ls, label = METHOD_STYLES[method]
                    ax.fill_between(xs_m, ys_lo, ys_hi, color=color,
                                    alpha=0.14, linewidth=0)
                    line, = ax.plot(xs_m, ys_m, color=color, marker=marker,
                                    linestyle=ls, label=label)
                    legend_handles.setdefault(method, line)
                    plotted = True
            if plotted:
                ax.set_yscale('log')
            else:
                ax.text(0.5, 0.5, 'no data', ha='center', va='center',
                        transform=ax.transAxes, color=TEXT_SECONDARY)
            ax.set_title(
                f'{TASK_LABELS.get(task, task)}\n'
                f'Extrap. error, clean start '
                f'({GRAPH_LABELS.get(graph, graph)})',
                fontsize=9)
            if r_idx == nrows - 1:
                ax.set_xlabel('Noise std σ')

    if legend_handles:
        ordered = [legend_handles[m] for m in METHOD_NAMES
                   if m in legend_handles]
        labels = [METHOD_STYLES[m][3] for m in METHOD_NAMES
                  if m in legend_handles]
        fig.legend(ordered, labels, loc='upper center',
                   ncol=len(ordered), fontsize=8.5, frameon=False,
                   bbox_to_anchor=(0.5, 1.0))

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f'\nwrote {fig_path}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Held-out Kuramoto trajectory prediction with an '
        'independent DOP853 solver.')
    parser.add_argument('--graphs', nargs='+', default=GRAPH_NAMES,
                        choices=GRAPH_NAMES)
    parser.add_argument('--tasks', nargs='+', default=TASK_NAMES,
                        choices=TASK_NAMES)
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument('--noise', type=float, nargs='+',
                        default=DEFAULT_NOISE)
    parser.add_argument('--k_true', type=float, default=0.5,
                        help='Ground-truth coupling strength K*.')
    parser.add_argument('--num_train', type=int, default=8)
    parser.add_argument('--num_test', type=int, default=8)
    parser.add_argument('--obs_dt', type=float, default=0.2)
    parser.add_argument('--train_time', type=float, default=4.0)
    parser.add_argument('--test_time', type=float, default=8.0)
    parser.add_argument('--fit_step', type=float, default=0.1)
    parser.add_argument('--window', type=int, default=5,
                        help='Multiple-shooting horizon (observation steps).')
    parser.add_argument('--iters', type=int, default=300,
                        help='Adam iterations for gradient method.')
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--cpu_threads', type=int, default=4)
    parser.add_argument('--out', type=str, required=True,
                        help='Output JSON path.')
    parser.add_argument('--fig', type=str, default=None,
                        help='Optional output figure PNG path.')
    parser.add_argument('--fig_noise', type=float, default=0.1)
    parser.add_argument('--fig_graph', type=str, default='er',
                        choices=GRAPH_NAMES)
    parser.add_argument('--plot_only', action='store_true',
                        help='Redraw --fig from existing --out JSON.')
    parser.add_argument('--resume', action='store_true',
                        help='Skip entries already saved in --out JSON.')
    parser.add_argument('--quick', action='store_true',
                        help='Smoke test: karate, seed 0, noise 0.1, '
                        '2 train/test trajectories, 20 Adam iterations.')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.graphs = ['karate']
        args.seeds = [0]
        args.noise = [0.1]
        args.num_train = 2
        args.num_test = 2
        args.iters = 20

    if args.plot_only:
        with open(args.out) as f:
            results = json.load(f)
        print_sanity_checks(results.get('sanity_checks', {}))
        print_summary(results)
        if args.fig is not None:
            plot_figure(results, args.fig, args.fig_graph, args.fig_noise)
        return

    torch.set_num_threads(args.cpu_threads)
    num_train_steps, t_train = build_time_grid(args.train_time, args.obs_dt)
    num_test_steps, t_test = build_time_grid(args.test_time, args.obs_dt)
    if num_test_steps < num_train_steps:
        raise ValueError('test_time must be >= train_time')

    records = []
    done_keys = set()
    existing_checks = {}
    if args.resume and osp.exists(args.out):
        with open(args.out) as f:
            existing = json.load(f)
        records = existing.get('records', [])
        existing_checks = existing.get('sanity_checks', {})
        for rec in records:
            done_keys.add((
                rec['graph'],
                rec['task'],
                round(float(rec['noise']), 12),
                int(rec['seed']),
            ))
        print(f'[resume] loaded {len(records)} existing records from '
              f'{args.out}', flush=True)

    config = dict(
        graphs=list(args.graphs),
        tasks=list(args.tasks),
        seeds=list(args.seeds),
        noise=list(args.noise),
        k_true=args.k_true,
        num_train=args.num_train,
        num_test=args.num_test,
        obs_dt=args.obs_dt,
        train_time=args.train_time,
        test_time=args.test_time,
        test_times=t_test.tolist(),
        fit_step=args.fit_step,
        window=args.window,
        iters=args.iters,
        lr=args.lr,
        scheduler='CosineAnnealingLR(eta_min=1e-4)',
        dtype='float64',
        device='cpu',
        cpu_threads=args.cpu_threads,
        quick=args.quick,
        truth_solver=TRUTH_SOLVER_INFO,
        regression_solver=REGRESSION_INFO,
    )

    results = dict(
        config=config,
        sanity_checks=existing_checks,
        records=records,
        summary=summarize_records(records),
    )

    cached_seed0 = {}
    for graph_name in args.graphs:
        for seed in args.seeds:
            needed_tasks = [
                task for task in args.tasks
                if any((graph_name, task, round(float(s), 12), seed)
                       not in done_keys for s in args.noise)
            ]
            if not needed_tasks:
                continue

            instance = generate_seed_instance(graph_name, seed, args,
                                              num_train_steps)
            truth_map = {}
            for task in needed_tasks:
                truth_task = make_task_truth(
                    instance, task, args.k_true, t_train, t_test)
                truth_map[task] = truth_task
                h_fit = compute_h_fit(
                    task, instance['sym_ei'], instance['num_nodes'],
                    args.k_true, truth_task['adj_true'], args.obs_dt,
                    args.fit_step)

                for sigma in args.noise:
                    key = (graph_name, task, round(float(sigma), 12), seed)
                    if key in done_keys:
                        continue
                    rec = run_single_entry(
                        instance, truth_task, task, sigma, h_fit, args,
                        t_test, num_train_steps, num_test_steps)
                    records.append(rec)
                    done_keys.add(key)
                    results['summary'] = summarize_records(records)
                    save_json(results, args.out)

                    gm = rec['methods']['gradient']
                    rm = rec['methods']['regression']
                    om = rec['methods']['oracle']
                    print(
                        f'[{graph_name}/{task} sigma={sigma:g} seed={seed}] '
                        f'extrap(noisy/clean): '
                        f'grad={gm["extrap_error"]:.4f}/'
                        f'{gm["clean_start"]["extrap_error"]:.4f} '
                        f'reg={rm["extrap_error"]:.4f}/'
                        f'{rm["clean_start"]["extrap_error"]:.4f} '
                        f'orc={om["extrap_error"]:.4f}/'
                        f'{om["clean_start"]["extrap_error"]:.4f} '
                        f'(h_fit={h_fit:.4g}, {gm["wall_sec"]:.1f}s)',
                        flush=True)

            if seed == 0:
                cached_seed0[graph_name] = (instance, truth_map)

    results['sanity_checks'] = run_sanity_checks(
        args, t_train, t_test, num_train_steps, num_test_steps,
        existing_checks, cached_seed0)
    results['summary'] = summarize_records(records)
    save_json(results, args.out)

    print_sanity_checks(results['sanity_checks'])
    print_summary(results)
    if args.fig is not None:
        plot_figure(results, args.fig, args.fig_graph, args.fig_noise)


if __name__ == '__main__':
    main()
