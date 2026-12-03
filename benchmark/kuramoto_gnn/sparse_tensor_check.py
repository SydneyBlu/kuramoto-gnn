"""Checks `KuramotoGNN` with `torch_sparse.SparseTensor` inputs on Cora.

1. In float64, logits and parameter gradients for `SparseTensor` and
   `torch.sparse` CSR inputs match those for `edge_index` inputs, for exact
   and mean-field coupling, normalized over target and source nodes, and with
   attention replaced by the values of a weighted `SparseTensor`.
2. 50 epochs of training with `SparseTensor` inputs reach the accuracy of
   `edge_index` inputs.

Usage (from the repository root):
    python benchmark/kuramoto_gnn/sparse_tensor_check.py
"""
import sys

import torch
import torch.nn.functional as F
import torch_sparse

import torch_geometric.transforms as T
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.datasets import Planetoid
from torch_geometric.typing import WITH_TORCH_SPARSE, SparseTensor

print('torch', torch.__version__, '| torch_sparse', torch_sparse.__version__)
assert WITH_TORCH_SPARSE
dataset = Planetoid('data/Planetoid', 'Cora', transform=T.NormalizeFeatures())
data = dataset[0]
adj = T.ToSparseTensor(remove_edge_index=False)(data.clone()).adj_t
csr = T.ToSparseTensor(remove_edge_index=False,
                       layout=torch.sparse_csr)(data.clone()).adj_t
assert isinstance(adj, SparseTensor) and csr.layout == torch.sparse_csr
weight = torch.rand(data.num_edges, generator=torch.Generator().manual_seed(0))
# `ToSparseTensor` transposes, so `adj_t[i, j]` is the weight of edge (j, i):
weighted = SparseTensor(row=data.edge_index[1], col=data.edge_index[0],
                        value=weight.double(),
                        sparse_sizes=(data.num_nodes, data.num_nodes))
fails = 0


def outputs(model, x, adj, edge_weight=None):
    model.zero_grad()
    out = model(x, adj, edge_weight) if edge_weight is not None else model(
        x, adj)
    F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
    grad = torch.cat([p.grad.flatten() for p in model.parameters()
                      if p.grad is not None])
    return out.detach(), grad


cases = [(m, n, True) for m in [False, True] for n in ['target', 'source']]
cases += [(False, 'target', False)]
for mean_field, normalize_over, attention in cases:
    torch.manual_seed(0)
    model = KuramotoGNN(dataset.num_features, 16, dataset.num_classes,
                        time=2.0, heads=2, mean_field=mean_field,
                        normalize_over=normalize_over,
                        attention=attention).double()
    x = data.x.double()
    if attention:
        ref = outputs(model, x, data.edge_index)
        others = {'SparseTensor': outputs(model, x, adj),
                  'csr': outputs(model, x, csr)}
    else:
        ref = outputs(model, x, data.edge_index, weight.double())
        others = {'SparseTensor': outputs(model, x, weighted)}
    for name, (out, grad) in others.items():
        d_out = (out - ref[0]).abs().max().item()
        d_grad = ((grad - ref[1]).abs().max() / ref[1].abs().max()).item()
        ok = d_out < 1e-10 and d_grad < 1e-10
        fails += not ok
        print(f'mean_field={mean_field!s:5} normalize_over={normalize_over:6} '
              f'attention={attention!s:5} {name:12s}: max |logit diff| '
              f'{d_out:.1e}, max rel. grad diff {d_grad:.1e} '
              f'{"OK" if ok else "FAILED"}')


def train(adj_input, epochs=50):
    torch.manual_seed(0)
    model = KuramotoGNN(dataset.num_features, 64, dataset.num_classes,
                        coupling=1.0, time=8.0, input_dropout=0.5,
                        dropout=0.5, heads=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01,
                                 weight_decay=5e-4)
    best_val = test = 0.0
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, adj_input)
        F.cross_entropy(out[data.train_mask],
                        data.y[data.train_mask]).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(data.x, adj_input).argmax(dim=-1)
        val = (pred[data.val_mask] == data.y[data.val_mask]).float().mean()
        if val > best_val:
            best_val = float(val)
            test = float((pred[data.test_mask] == data.y[data.test_mask])
                         .float().mean())
    return test


acc_sparse, acc_edge = train(adj), train(data.edge_index)
print(f'50 epochs: test accuracy {100 * acc_sparse:.1f}% (SparseTensor), '
      f'{100 * acc_edge:.1f}% (edge_index)')
fails += abs(acc_sparse - acc_edge) > 0.02
print('SPARSETENSOR CHECK', 'PASSED' if fails == 0 else f'FAILED ({fails})')
sys.exit(int(fails > 0))
