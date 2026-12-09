"""Explains the differences that `sparse_tensor_check.py` finds.

In float64, `sparse_tensor_check.py` finds that `SparseTensor` and
`torch.sparse` CSR inputs agree with `edge_index` inputs to about 1e-16 with
attention normalized over target nodes, but only to about 1e-9 with attention
normalized over source nodes and 1e-6 with random edge weights. For sparse
inputs, `KuramotoConv` computes sum_j a_ij sin(x_j - x_i) as
cos(x_i) sum_j a_ij sin(x_j) - sin(x_i) sum_j a_ij cos(x_j), which rounds
differently. This script tests whether the integration amplifies these
rounding differences, which it should where the coefficients of a node sum to
much more than one (RK4 with step size 1 is then outside its stability
region). For each configuration of `sparse_tensor_check.py`, it prints
1. the largest sum of coupling coefficients over the neighbors of a node;
2. the differences to `edge_index` inputs for a single evaluation of the
   vector field (one Euler step of size 1), for the integration of
   `sparse_tensor_check.py` (RK4, step size 1, T = 2), and for RK4 with step
   size 0.02;
3. how much the output for `edge_index` inputs itself changes under a random
   relative perturbation of 1e-15 of the input features.

Usage (from the repository root):
    python benchmark/kuramoto_gnn/sparse_conditioning_check.py
"""
import torch
import torch.nn.functional as F
import torch_sparse

import torch_geometric.transforms as T
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.datasets import Planetoid
from torch_geometric.typing import WITH_TORCH_SPARSE, SparseTensor
from torch_geometric.utils import add_remaining_self_loops, scatter

print('torch', torch.__version__, '| torch_sparse', torch_sparse.__version__)
assert WITH_TORCH_SPARSE
dataset = Planetoid('data/Planetoid', 'Cora', transform=T.NormalizeFeatures())
data = dataset[0]
adj = T.ToSparseTensor(remove_edge_index=False)(data.clone()).adj_t
csr = T.ToSparseTensor(remove_edge_index=False,
                       layout=torch.sparse_csr)(data.clone()).adj_t
weight = torch.rand(data.num_edges, generator=torch.Generator().manual_seed(0))
# `ToSparseTensor` transposes, so `adj_t[i, j]` is the weight of edge (j, i):
weighted = SparseTensor(row=data.edge_index[1], col=data.edge_index[0],
                        value=weight.double(),
                        sparse_sizes=(data.num_nodes, data.num_nodes))
x = data.x.double()
noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(1),
                    dtype=torch.float64)
x_perturbed = x * (1 + 1e-15 * noise)


def outputs(model, x, adj, edge_weight=None):
    model.zero_grad()
    out = model(x, adj, edge_weight) if edge_weight is not None else model(
        x, adj)
    F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
    grad = torch.cat([p.grad.flatten() for p in model.parameters()
                      if p.grad is not None])
    return out.detach(), grad


def diff(a, b):
    d_out = (a[0] - b[0]).abs().max().item()
    d_grad = ((a[1] - b[1]).abs().max() / b[1].abs().max()).item()
    return f'{d_out:.0e} / {d_grad:.0e}'


@torch.no_grad()
def max_coefficient_sum(model):
    conv = model.conv
    edge_index, _ = add_remaining_self_loops(data.edge_index,
                                             num_nodes=data.num_nodes)
    if conv.attention:
        h = model.encoder(x)
        H, C = conv.heads, conv.attention_channels // conv.heads
        alpha = conv.edge_updater(edge_index,
                                  query=conv.lin_query(h).view(-1, H, C),
                                  key=conv.lin_key(h).view(-1, H, C),
                                  batch=None)
    else:
        _, alpha = add_remaining_self_loops(data.edge_index, weight.double(),
                                            fill_value=1.0,
                                            num_nodes=data.num_nodes)
    return scatter(alpha, edge_index[1], dim_size=data.num_nodes,
                   reduce='sum').max().item()


SETTINGS = {
    'one Euler step': dict(method='euler', time=1.0, step_size=1.0),
    'RK4, step 1': dict(method='rk4', time=2.0, step_size=1.0),
    'RK4, step 0.02': dict(method='rk4', time=2.0, step_size=0.02),
}
cases = [(m, n, True) for m in [False, True] for n in ['target', 'source']]
cases += [(False, 'target', False)]
print('Differences to edge_index inputs, as max |logit diff| / max relative '
      'gradient diff:')
for mean_field, normalize_over, attention in cases:
    name = (f'mean_field={mean_field!s:5} normalize_over={normalize_over:6} '
            f'attention={attention!s:5}')
    for setting, kwargs in SETTINGS.items():
        torch.manual_seed(0)
        model = KuramotoGNN(dataset.num_features, 16, dataset.num_classes,
                            heads=2, mean_field=mean_field,
                            normalize_over=normalize_over,
                            attention=attention, **kwargs).double()
        if attention:
            ref = outputs(model, x, data.edge_index)
            pert = outputs(model, x_perturbed, data.edge_index)
            others = {'SparseTensor': outputs(model, x, adj),
                      'csr': outputs(model, x, csr)}
        else:
            ref = outputs(model, x, data.edge_index, weight.double())
            pert = outputs(model, x_perturbed, data.edge_index,
                           weight.double())
            others = {'SparseTensor': outputs(model, x, weighted)}
        if setting == 'one Euler step':
            print(f'{name}: largest coefficient sum of a node '
                  f'{max_coefficient_sum(model):.1f}')
        print(f'  {setting:15s} ' + ', '.join(
            f'{k} {diff(v, ref)}' for k, v in others.items()) +
              f'; edge_index with perturbed input {diff(pert, ref)}')
