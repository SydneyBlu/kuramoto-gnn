r"""Evaluates PyG's `KuramotoGNN` on WebKB (Texas, Wisconsin, Cornell),
ogbn-arxiv, and the heterophilous graphs roman-empire and amazon-ratings,
alongside matched 2-layer MLP and GCN baselines.

Reuses the hyperparameter mapping of `compare_official.py` for the official
per-dataset configurations (`best_params.py`, `file_run_many_time_heterophilic`
and `run_ogb.sh` of the official KuramotoGNN repository):
* `kuramoto_official`: official per-dataset hyperparameters (see
  `OFFICIAL_PARAMS` for the integration time and coupling) mapped onto PyG's
  `KuramotoGNN` / `KuramotoConv` options (`mean_field=True`,
  `detach_omega=True`, `clamp=True`, dataset-specific `normalization` and
  `normalize_over`, `dopri5` with official tolerances, and flipped `edge_index`
  on directed WebKB graphs to match the official `target_to_source`
  aggregation). Settings that `KuramotoConv` / `KuramotoGNN` cannot express
  (`batch_norm=True` on ogbn-arxiv, constant `1e-5` Q/K initialization,
  test-time ODE early stopping `GNNEarly`, and `max_nfe` guards) are recorded
  in each output record.
* `kuramoto`: the same hyperparameters with the paper equation (PyG defaults:
  exact coupling, softmax, normalization over target nodes, no clamp, and
  gradients through the natural frequencies).
* `kuramoto_omega0`: `kuramoto` with zero natural frequencies (`Omega = 0`).
* `mlp`: 2-layer MLP with the same hidden width, dropouts and optimizer.
* `gcn`: 2-layer `torch_geometric.nn.GCN` with the same width, dropout and
  optimizer.

WebKB graphs are loaded through `torch_geometric.datasets.WebKB` with their 10
standard splits and kept directed, matching the official `data_heterophilic.py`
loader. `ogbn-arxiv` is loaded through `PygNodePropPredDataset` from the
optional `ogb` package with the official split and made undirected as in the
official `data.py`. On `ogbn-arxiv`, `--adjoint` defaults to enabled.
`roman-empire` and `amazon-ratings` (Platonov et al., ICLR 2023; Table 7 of
the paper) are loaded through `HeterophilousGraphDataset` (undirected) with
their 10 standard splits. The official repository has no loader or settings
for them, so they use the setup of `examples/contrib/kuramoto_gnn.py` (see
`OFFICIAL_PARAMS`) and support all models except `kuramoto_official`.
KuramotoGNN takes `edge_index` on all datasets by default: with CSR input
(`--sparse`), PyTorch (2.10) forms the gradient w.r.t. the attention
coefficients as a dense N x N matrix, which needs 107 GiB on ogbn-arxiv.

Usage:
    python benchmark/kuramoto_gnn/other_datasets.py \
        --dataset texas --out results/other_datasets/texas.json
    python benchmark/kuramoto_gnn/other_datasets.py \
        --dataset wisconsin --out results/other_datasets/wisconsin.json
    python benchmark/kuramoto_gnn/other_datasets.py \
        --dataset cornell --out results/other_datasets/cornell.json
    python benchmark/kuramoto_gnn/other_datasets.py \
        --dataset ogbn-arxiv --seeds 0 1 2 \
        --out results/other_datasets/ogbn_arxiv.json
    python benchmark/kuramoto_gnn/other_datasets.py \
        --dataset roman-empire --models kuramoto kuramoto_omega0 mlp gcn \
        --out results/other_datasets/roman_empire.json
"""
import argparse
import contextlib
import json
import math
import os
import os.path as osp
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from torch_geometric.contrib.nn.conv.kuramoto_conv import FIXED_GRID_METHODS
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import (
    BaseStorage,
    EdgeStorage,
    GlobalStorage,
    NodeStorage,
)
from torch_geometric.datasets import HeterophilousGraphDataset, WebKB
from torch_geometric.nn import GCN
from torch_geometric.utils import to_torch_csr_tensor, to_undirected

from common import ROOT, get_device, seed_everything

WEBKB_DATASETS = ('texas', 'wisconsin', 'cornell')
HETEROPHILOUS_DATASETS = ('roman-empire', 'amazon-ratings')
SPLIT_DATASETS = WEBKB_DATASETS + HETEROPHILOUS_DATASETS  # 10 splits each
ALL_DATASETS = WEBKB_DATASETS + ('ogbn-arxiv', ) + HETEROPHILOUS_DATASETS
ALL_MODELS = ('kuramoto_official', 'kuramoto', 'kuramoto_omega0', 'mlp', 'gcn')
KURAMOTO_MODELS = ('kuramoto_official', 'kuramoto', 'kuramoto_omega0')

# Per-dataset official hyperparameters from `src/best_params.py` of the
# official KuramotoGNN repository, except for the integration time and the
# coupling strength: `best_params.py` omits `coupling_strength` and leaves
# Cora's `time=18.294754260552843` on WebKB, while `run_GNN.py` sets both from
# the command line. `file_run_many_time_heterophilic.sh` sweeps `time` in
# {0.01, 0.005, 0.001} and `coupling_strength` in {0.5, ..., 0.001} (on
# Cornell only) without recording the chosen values, so WebKB uses the
# largest values of that grid, T = 0.01 and K = 0.5. `run_ogb.sh` sweeps
# `time` around 3.6760155951687636 (the value of `best_params.py`) and
# `coupling_strength` in {0.5, 0.7, 0.9} on ogbn-arxiv; K = 0.9 is the
# largest of these. All fields below are stored in each JSON record, and
# `time`/`coupling`/`method`/`step_size`/`epochs`/`patience`/`adjoint_method`/
# `adjoint_step_size` can be overridden. The official repository has no
# settings for roman-empire and amazon-ratings; their entries follow
# `examples/contrib/kuramoto_gnn.py` (64 hidden channels, 8 heads, K = 1,
# T = 8, RK4 with step size 1, Adam with learning rate 0.01 and weight decay
# 5e-4, dropout 0.5), with up to 500 epochs and patience 100 for these
# larger graphs.
_EXAMPLE_PARAMS = dict(
    hidden_dim=64,
    heads=8,
    attention_dim=None,
    attention_norm_idx=0,
    square_plus=False,
    self_loop_weight=1,
    input_dropout=0.5,
    dropout=0.5,
    batch_norm=False,
    optimizer='adam',
    lr=0.01,
    decay=5e-4,
    epoch=500,
    patience=100,
    method='rk4',
    step_size=1.0,
    time=8.0,
    coupling_strength=1.0,
    tol_scale=1.0,
    adjoint=False,
    adjoint_method=None,
    adjoint_step_size=1.0,
    tol_scale_adjoint=1.0,
    early_stop_ode=False,
)
OFFICIAL_PARAMS = {
    'texas': dict(
        hidden_dim=256,
        heads=2,
        attention_dim=32,
        attention_norm_idx=1,
        square_plus=True,
        self_loop_weight=1,
        input_dropout=0.5,
        dropout=0.16878964627763316,
        batch_norm=False,
        optimizer='adamax',
        lr=0.042924849756740397,
        decay=0.00907685443154266,
        epoch=1500,
        patience=100,
        method='dopri5',
        step_size=1.0,
        time=0.01,
        coupling_strength=0.5,
        tol_scale=821.9773048827274,
        adjoint=False,
        adjoint_method=None,
        adjoint_step_size=1.0,
        tol_scale_adjoint=1.0,
        early_stop_ode=False,
    ),
    'wisconsin': dict(
        hidden_dim=32,
        heads=2,
        attention_dim=32,
        attention_norm_idx=1,
        square_plus=True,
        self_loop_weight=1,
        input_dropout=0.5,
        dropout=0.26878964627763316,
        batch_norm=False,
        optimizer='adamax',
        lr=0.042924849756740397,
        decay=0.00907685443154266,
        epoch=1500,
        patience=100,
        method='dopri5',
        step_size=1.0,
        time=0.01,
        coupling_strength=0.5,
        tol_scale=821.9773048827274,
        adjoint=False,
        adjoint_method=None,
        adjoint_step_size=1.0,
        tol_scale_adjoint=1.0,
        early_stop_ode=False,
    ),
    'cornell': dict(
        hidden_dim=32,
        heads=2,
        attention_dim=32,
        attention_norm_idx=1,
        square_plus=True,
        self_loop_weight=1,
        input_dropout=0.5,
        dropout=0.1878964627763316,
        batch_norm=False,
        optimizer='adamax',
        lr=0.082924849756740397,
        decay=0.00507685443154266,
        epoch=1500,
        patience=100,
        method='dopri5',
        step_size=1.0,
        time=0.01,
        coupling_strength=0.5,
        tol_scale=821.9773048827274,
        adjoint=False,
        adjoint_method=None,
        adjoint_step_size=1.0,
        tol_scale_adjoint=1.0,
        early_stop_ode=False,
    ),
    'ogbn-arxiv': dict(
        hidden_dim=64,
        heads=2,
        attention_dim=32,
        attention_norm_idx=0,
        square_plus=False,
        self_loop_weight=1,
        input_dropout=0.0,
        dropout=0.11594990901233933,
        batch_norm=True,
        optimizer='adam',
        lr=0.005451476553977102,
        decay=0.0,
        epoch=100,
        patience=100,
        method='dopri5',
        step_size=1.0,
        time=3.6760155951687636,
        coupling_strength=0.9,
        tol_scale=11353.558848254957,
        adjoint=True,
        adjoint_method='rk4',
        adjoint_step_size=1.0,
        tol_scale_adjoint=1.0,
        early_stop_ode=True,
    ),
}
for _name in HETEROPHILOUS_DATASETS:
    OFFICIAL_PARAMS[_name] = _EXAMPLE_PARAMS


def unsupported_official_settings(dataset_name, opt):
    r"""Lists official settings that :class:`KuramotoConv` /
    :class:`KuramotoGNN` cannot express and the fallback used instead."""
    notes = {
        'qk_init_1e-5': (
            'Official SpGraphTransAttentionLayer initializes Q/K weights to '
            'constant 1e-5; kept KuramotoConv default Linear initialization.'),
        'max_nfe': (
            'Official LaplacianODEFunc aborts after max_nfe=10000 '
            'evaluations; omitted (KuramotoConv has no max_nfe guard).'),
    }
    if opt['batch_norm']:
        notes['batch_norm'] = (
            'Official GNN applies BatchNorm1d after the linear encoder and '
            'before clamping; omitted (KuramotoGNN has no batch_norm option).')
    if opt['adjoint']:
        notes['adjoint_params'] = (
            'Official AttODEblock calls odeint_adjoint without '
            'adjoint_params, so its attention weights (computed before the '
            'solve) pass no gradient to Q/K or the encoder; KuramotoConv '
            'backpropagates through them.')
    if opt['early_stop_ode']:
        notes['early_stop_ode'] = (
            'Official run_ogb.sh omits --no_early and evaluates intermediate '
            'ODE times up to 3*T via GNNEarly; integrated to fixed T instead.')
    if dataset_name in WEBKB_DATASETS:
        notes['directed_flow'] = (
            'Official spmm aggregates edge_index[1] -> edge_index[0] on '
            'directed WebKB graphs; matched by flipping edge_index for '
            'kuramoto_official.')
    return notes


class ZeroOmegaKuramotoGNN(KuramotoGNN):
    r""":class:`KuramotoGNN` with all natural frequencies set to zero
    (:math:`\boldsymbol{\Omega} = \mathbf{0}`), matching
    :func:`common.make_kuramoto` with :obj:`zero_omega=True`."""
    def forward(self, x, edge_index, edge_weight=None):
        x = F.dropout(x, p=self.input_dropout, training=self.training)
        x = self.encoder(x)
        if self.clamp:
            x = x.clamp(min=0.0, max=math.pi)
        x = self.conv(x, edge_index, edge_weight, omega=torch.zeros_like(x))
        if self.act is not None:
            x = self.act(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.decoder(x)


class TwoLayerMLP(torch.nn.Module):
    r"""Two-layer MLP baseline with the same hidden width and dropouts as
    :class:`KuramotoGNN`."""
    def __init__(self, in_channels, hidden_channels, out_channels,
                 input_dropout=0.0, dropout=0.0):
        super().__init__()
        self.input_dropout = input_dropout
        self.dropout = dropout
        self.lin1 = torch.nn.Linear(in_channels, hidden_channels)
        self.lin2 = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index=None):
        x = F.dropout(x, p=self.input_dropout, training=self.training)
        x = self.lin1(x).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)


def get_optimizer(opt, model):
    r"""Mirrors :func:`compare_official.get_optimizer`."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizers = dict(
        sgd=torch.optim.SGD,
        rmsprop=torch.optim.RMSprop,
        adagrad=torch.optim.Adagrad,
        adam=torch.optim.Adam,
        adamax=torch.optim.Adamax,
    )
    return optimizers[opt['optimizer']](params, lr=opt['lr'],
                                        weight_decay=opt['decay'])


def build_solver_kwargs(opt, method, use_adjoint):
    r"""Builds :obj:`solver_kwargs` forwarded to :obj:`torchdiffeq`, matching
    :func:`compare_official.make_pyg_model` and adding official adjoint solver
    settings when :obj:`use_adjoint=True`."""
    solver_kwargs = {}
    if method not in FIXED_GRID_METHODS:
        solver_kwargs['rtol'] = opt['tol_scale'] * 1e-9
        solver_kwargs['atol'] = opt['tol_scale'] * 1e-7
    if use_adjoint and opt.get('adjoint_method') is not None:
        adj_method = opt['adjoint_method']
        solver_kwargs['adjoint_method'] = adj_method
        if adj_method in FIXED_GRID_METHODS:
            solver_kwargs['adjoint_options'] = dict(
                step_size=opt['adjoint_step_size'])
        solver_kwargs['adjoint_rtol'] = opt['tol_scale_adjoint'] * 1e-9
        solver_kwargs['adjoint_atol'] = opt['tol_scale_adjoint'] * 1e-7
    return solver_kwargs


def make_model(model_name, num_features, num_classes, opt, method, step_size,
               time_t, coupling, use_adjoint):
    r"""Constructs one of the five models and returns :obj:`(model, cfg)`."""
    if model_name == 'mlp':
        model = TwoLayerMLP(
            num_features,
            opt['hidden_dim'],
            num_classes,
            input_dropout=opt['input_dropout'],
            dropout=opt['dropout'],
        )
        cfg = dict(
            hidden_channels=opt['hidden_dim'],
            input_dropout=opt['input_dropout'],
            dropout=opt['dropout'],
            num_layers=2,
        )
        return model, cfg

    if model_name == 'gcn':
        model = GCN(
            in_channels=num_features,
            hidden_channels=opt['hidden_dim'],
            num_layers=2,
            out_channels=num_classes,
            dropout=opt['dropout'],
        )
        cfg = dict(
            hidden_channels=opt['hidden_dim'],
            input_dropout=0.0,
            dropout=opt['dropout'],
            num_layers=2,
        )
        return model, cfg

    # Mirrors `compare_official.make_pyg_model`:
    if model_name == 'kuramoto_official':
        variant = dict(
            normalization='squareplus' if opt['square_plus'] else 'softmax',
            normalize_over='source' if opt['attention_norm_idx'] else 'target',
            mean_field=True,
            detach_omega=True,
            clamp=True,
        )
    else:  # Paper equation (`kuramoto` and `kuramoto_omega0`):
        variant = dict(
            normalization='softmax',
            normalize_over='target',
            mean_field=False,
            detach_omega=False,
            clamp=False,
        )

    solver_kwargs = build_solver_kwargs(opt, method, use_adjoint)
    cls = (ZeroOmegaKuramotoGNN
           if model_name == 'kuramoto_omega0' else KuramotoGNN)
    model = cls(
        num_features,
        opt['hidden_dim'],
        num_classes,
        coupling=coupling,
        time=time_t,
        input_dropout=opt['input_dropout'],
        dropout=opt['dropout'],
        method=method,
        step_size=step_size,
        heads=opt['heads'],
        attention_channels=opt['attention_dim'],
        add_self_loops=opt['self_loop_weight'] > 0,
        adjoint=use_adjoint,
        solver_kwargs=solver_kwargs,
        **variant,
    )
    cfg = dict(
        hidden_channels=opt['hidden_dim'],
        coupling=coupling,
        time=time_t,
        input_dropout=opt['input_dropout'],
        dropout=opt['dropout'],
        method=method,
        step_size=step_size if method in FIXED_GRID_METHODS else None,
        heads=opt['heads'],
        attention_channels=opt['attention_dim'],
        add_self_loops=opt['self_loop_weight'] > 0,
        adjoint=use_adjoint,
        solver_kwargs=solver_kwargs,
        zero_omega=(model_name == 'kuramoto_omega0'),
        **variant,
    )
    return model, cfg


def load_dataset(name, data_root, device):
    r"""Loads WebKB, ogbn-arxiv, roman-empire or amazon-ratings onto
    :obj:`device`.

    Returns :obj:`(data, num_features, num_classes, undirected)`.
    """
    if name in WEBKB_DATASETS:
        path = osp.join(data_root, 'WebKB')
        dataset = WebKB(root=path, name=name)
        data = dataset[0].to(device)
        # Official `data_heterophilic.py` keeps WebKB graphs directed.
        return data, int(dataset.num_features), int(dataset.num_classes), False

    if name in HETEROPHILOUS_DATASETS:
        path = osp.join(data_root, 'HeterophilousGraphDataset')
        dataset = HeterophilousGraphDataset(root=path, name=name)
        data = dataset[0].to(device)
        # The loader makes the graphs undirected:
        return data, int(dataset.num_features), int(dataset.num_classes), True

    try:
        from ogb.nodeproppred import PygNodePropPredDataset
    except ImportError as e:
        raise ImportError(
            "Loading 'ogbn-arxiv' requires the optional 'ogb' package. "
            'Install it with `pip install ogb`.') from e

    path = osp.join(data_root, 'ogb')
    # OGB calls `torch.load` without `weights_only=False`; allowlist PyG's
    # Data/Storage classes so loading works on PyTorch >= 2.6.
    ctx = (torch.serialization.safe_globals([
        DataEdgeAttr,
        DataTensorAttr,
        GlobalStorage,
        BaseStorage,
        NodeStorage,
        EdgeStorage,
    ]) if hasattr(torch.serialization, 'safe_globals') else
           contextlib.nullcontext())
    with ctx:
        dataset = PygNodePropPredDataset(name='ogbn-arxiv', root=path)
    split_idx = dataset.get_idx_split()
    data = dataset[0]
    data.y = data.y.view(-1)
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    for attr, key in [('train_mask', 'train'), ('val_mask', 'valid'),
                      ('test_mask', 'test')]:
        mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        mask[split_idx[key]] = True
        setattr(data, attr, mask)
    data = data.to(device)
    return data, int(dataset.num_features), int(dataset.num_classes), True


def get_split_masks(data, dataset_name, split):
    if dataset_name in SPLIT_DATASETS:
        return (data.train_mask[:, split], data.val_mask[:, split],
                data.test_mask[:, split])
    return data.train_mask, data.val_mask, data.test_mask


def train_eval(model, data, adj, masks, opt, epochs, patience, grad_clip=5.0):
    r"""Full-batch training loop with validation-accuracy model selection."""
    train_mask, val_mask, test_mask = masks
    optimizer = get_optimizer(opt, model)
    best_val_acc, best, stale, times = -1.0, None, 0, []
    final_loss = float('nan')
    epochs_run = 0

    if data.x.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        start = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        out = model(data.x, adj)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask])
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        final_loss = float(loss.detach())
        del out, loss

        model.eval()
        with torch.no_grad():
            pred = model(data.x, adj).argmax(dim=-1)
        accs = [
            (pred[m] == data.y[m]).float().mean().item()
            for m in (train_mask, val_mask, test_mask)
        ]
        if data.x.is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

        if best is None or accs[1] > best_val_acc:
            best_val_acc = accs[1]
            best = dict(epoch=epoch, train=accs[0], val=accs[1], test=accs[2])
            stale = 0
        else:
            stale += 1
            if patience and stale >= patience:
                break

    peak_gpu_mib = (torch.cuda.max_memory_allocated() / 2**20
                    if data.x.is_cuda else None)
    best['epochs_run'] = epochs_run
    best['final_loss'] = final_loss
    best['time_per_epoch'] = float(np.median(times))
    best['peak_gpu_mib'] = peak_gpu_mib
    return best


def check_torchdiffeq(models, method, use_adjoint):
    r"""Fails early with a clear message if :obj:`torchdiffeq` is needed."""
    needs_diffeq = (any(m in KURAMOTO_MODELS for m in models)
                    and (use_adjoint or method not in {'euler', 'rk4'}))
    if not needs_diffeq:
        return
    try:
        import torchdiffeq  # noqa: F401
    except ImportError as e:
        raise ImportError(
            f"Solver '{method}' with adjoint={use_adjoint} requires the "
            f"optional 'torchdiffeq' package. Install it with "
            f"`pip install torchdiffeq`.") from e


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate KuramotoGNN and baselines on WebKB, '
        'ogbn-arxiv, roman-empire and amazon-ratings.')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=ALL_DATASETS)
    parser.add_argument('--models', nargs='+', default=list(ALL_MODELS),
                        choices=ALL_MODELS)
    parser.add_argument('--splits', type=int, nargs='+',
                        default=list(range(10)),
                        help='Split indices (0..9) of WebKB, roman-empire '
                        'and amazon-ratings; ignored for ogbn-arxiv')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2],
                        help='Random seeds for ogbn-arxiv')
    parser.add_argument('--seed', type=int, default=0,
                        help='Base seed for the splits (seed + split)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override official epoch count')
    parser.add_argument('--patience', type=int, default=None,
                        help='Early-stopping patience (0 disables; defaults '
                        'to official patience=100)')
    parser.add_argument('--time', type=float, default=None,
                        help='Override integration time T')
    parser.add_argument('--coupling', type=float, default=None,
                        help='Override coupling strength K')
    parser.add_argument('--method', type=str, default=None,
                        help='Override ODE solver (e.g., dopri5, rk4, euler)')
    parser.add_argument('--step_size', type=float, default=None,
                        help='Override fixed-step solver step size')
    parser.add_argument('--adjoint', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='Use odeint_adjoint (default: True for '
                        'ogbn-arxiv, False otherwise)')
    parser.add_argument(
        '--adjoint_method', type=str, default=None,
        help="Override the solver of the adjoint pass (opt['adjoint_method'])")
    parser.add_argument(
        '--adjoint_step_size', type=float, default=None,
        help='Override the step size of a fixed-step adjoint solver '
        "(opt['adjoint_step_size'])")
    parser.add_argument('--sparse', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='Pass CSR adjacency to KuramotoGNN (default: '
                        'False; see the module docstring)')
    parser.add_argument('--data_root', type=str,
                        default=osp.join(ROOT, 'data'))
    parser.add_argument('--threads', type=int, default=None)
    parser.add_argument('--out', type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    opt = dict(OFFICIAL_PARAMS[args.dataset])
    if args.adjoint_method is not None:
        opt['adjoint_method'] = args.adjoint_method
    if args.adjoint_step_size is not None:
        opt['adjoint_step_size'] = args.adjoint_step_size
    epochs = opt['epoch'] if args.epochs is None else args.epochs
    patience = opt['patience'] if args.patience is None else args.patience
    time_t = opt['time'] if args.time is None else args.time
    coupling = (opt['coupling_strength']
                if args.coupling is None else args.coupling)
    method = opt['method'] if args.method is None else args.method
    step_size = opt['step_size'] if args.step_size is None else args.step_size
    is_arxiv = (args.dataset == 'ogbn-arxiv')
    use_adjoint = is_arxiv if args.adjoint is None else args.adjoint
    use_sparse = bool(args.sparse)

    if epochs < 1:
        raise ValueError(f"'--epochs' must be positive (got {epochs})")
    if not is_arxiv and any(s < 0 or s >= 10 for s in args.splits):
        raise ValueError(f'Splits must be in 0..9 (got {args.splits})')
    if (args.dataset in HETEROPHILOUS_DATASETS
            and 'kuramoto_official' in args.models):
        raise ValueError(f"No official settings exist for '{args.dataset}'; "
                         f"leave out 'kuramoto_official'")

    check_torchdiffeq(args.models, method, use_adjoint)

    device = get_device()
    data, num_features, num_classes, undirected = load_dataset(
        args.dataset, args.data_root, device)
    print(f'dataset: {args.dataset} ({data.num_nodes} nodes, '
          f'{data.edge_index.size(1)} edges, undirected={undirected}), '
          f'device: {device}, sparse={use_sparse}, adjoint={use_adjoint}',
          flush=True)

    # Precompute graph inputs once:
    edge_index = data.edge_index
    flipped_edge_index = edge_index.flip([0]) if not undirected else edge_index
    adj_csr = (to_torch_csr_tensor(edge_index.flip([0]),
                                   size=(data.num_nodes, data.num_nodes))
               if use_sparse else None)
    flipped_adj_csr = (to_torch_csr_tensor(
        flipped_edge_index.flip([0]), size=(data.num_nodes, data.num_nodes))
                       if (use_sparse and not undirected) else adj_csr)

    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    run_items = ([(0, seed) for seed in args.seeds] if is_arxiv else
                 [(split, args.seed + split) for split in args.splits])
    grad_clip = 5.0
    unsupported = unsupported_official_settings(args.dataset, opt)

    records = []
    for model_name in args.models:
        is_kuramoto = model_name in KURAMOTO_MODELS
        flip_edges = (model_name == 'kuramoto_official' and not undirected)
        model_sparse = (use_sparse and is_kuramoto)
        if model_sparse:
            adj = flipped_adj_csr if flip_edges else adj_csr
        else:
            adj = flipped_edge_index if flip_edges else edge_index

        for split, seed in run_items:
            seed_everything(seed)
            model, model_cfg = make_model(
                model_name, num_features, num_classes, opt, method, step_size,
                time_t, coupling, use_adjoint)
            model = model.to(device)
            masks = get_split_masks(data, args.dataset, split)
            cfg = dict(
                device=device.type,
                undirected=undirected,
                flip_edge_index=flip_edges,
                sparse=model_sparse,
                optimizer=opt['optimizer'],
                lr=opt['lr'],
                weight_decay=opt['decay'],
                epochs=epochs,
                patience=patience,
                grad_clip=grad_clip,
                **model_cfg,
            )
            if model_name == 'kuramoto_official':
                cfg['unsupported_official_settings'] = unsupported

            try:
                res = train_eval(model, data, adj, masks, opt, epochs,
                                 patience, grad_clip=grad_clip)
            except torch.cuda.OutOfMemoryError:
                res = dict(error='out of GPU memory')
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

            rec = dict(
                dataset=args.dataset,
                model=model_name,
                split=split,
                seed=seed,
                **res,
                config=cfg,
            )
            records.append(rec)
            print(json.dumps(rec), flush=True)
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            with open(args.out, 'w') as f:
                json.dump(records, f, indent=1)

    unit = 'seeds' if is_arxiv else 'splits'
    print(f'\n== {args.dataset} accuracy (%, mean ± population std over '
          f'{len(run_items)} {unit}) ==')
    print(f'{"model":20s} {"runs":>4s}  {"val acc (%)":>13s}  '
          f'{"test acc (%)":>13s}  {"epoch":>6s}  {"s/epoch":>8s}')
    for model_name in args.models:
        runs = [
            r for r in records if r['model'] == model_name and 'error' not in r
        ]
        if not runs:
            print(f'{model_name:20s} {0:4d}  (failed)')
            continue
        val_acc = 100.0 * np.array([r['val'] for r in runs])
        test_acc = 100.0 * np.array([r['test'] for r in runs])
        ep = statistics.mean(r['epoch'] for r in runs)
        sec = statistics.mean(r['time_per_epoch'] for r in runs)
        print(f'{model_name:20s} {len(runs):4d}  '
              f'{val_acc.mean():5.2f} ± {val_acc.std():5.2f}  '
              f'{test_acc.mean():5.2f} ± {test_acc.std():5.2f}  '
              f'{ep:6.1f}  {sec:8.4f}')


if __name__ == '__main__':
    main()
