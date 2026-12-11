"""Benchmarks the submitted KuramotoGNN against MLP, GCN and GAT baselines.

    python final_benchmark.py <planetoid root> <out.json>
        [--datasets Cora PubMed] [--models mlp gcn gat kuramoto k0]
        [--seeds 0 1 2 3 4] [--epochs 200]

Every model uses the protocol of `examples/contrib/kuramoto_gnn.py`:
row-normalized features (`NormalizeFeatures`), the public Planetoid split,
full-batch Adam with weight decay 5e-4 (lr 0.01; GAT 0.005, as in
`examples/gat.py`), 200 epochs, and the test accuracy of the weights with the
best validation accuracy (first such epoch). Each run calls
`torch_geometric.seed_everything(seed)` before building its model. No
hyperparameters were tuned for this benchmark.

* `mlp`: input dropout 0.5, Linear(F, 64), ReLU, dropout 0.5, Linear(64, C),
  i.e., KuramotoGNN's encoder and decoder without the oscillator layer.
* `gcn`: 2-layer GCN with 64 hidden channels and dropout 0.5 before each layer
  (the GCN of `public_split.py` with 64 hidden channels).
* `gat`: the 2-layer GAT of `examples/gat.py` (8 heads x 8 hidden channels,
  dropout 0.6).
* `kuramoto`: `KuramotoGNN` with the settings of `examples/contrib/
  kuramoto_gnn.py` (64 hidden channels, 8 heads, K = 1, T = 8, built-in RK4
  with step size 1, input and output dropout 0.5), on `edge_index`.
* `k0`: the same model with K = 0 (uncoupled: X(T) = (1 + T) X(0)).

Timing: the median over epochs of one training step plus one evaluation
forward pass ("epoch"), and of the training step alone, with
`torch.cuda.synchronize()` on GPUs. The peak memory is
`torch.cuda.max_memory_allocated()` during a run (GPU only).
"""
import argparse
import json
import statistics
import sys
import time

import torch
import torch.nn.functional as F

import torch_geometric
import torch_geometric.transforms as T
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv, GCNConv

parser = argparse.ArgumentParser()
parser.add_argument('root')
parser.add_argument('out')
parser.add_argument('--datasets', nargs='+', default=['Cora', 'PubMed'])
parser.add_argument('--models', nargs='+',
                    default=['mlp', 'gcn', 'gat', 'kuramoto', 'k0'])
parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--device', default='auto')
args = parser.parse_args()
device = torch_geometric.device(args.device)


class MLP(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.lin1 = torch.nn.Linear(in_channels, hidden_channels)
        self.lin2 = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.lin1(x).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        return self.lin2(x)


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)


class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads, dropout=0.6)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1,
                             concat=False, dropout=0.6)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.6, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.6, training=self.training)
        return self.conv2(x, edge_index)


def build(name, dataset):
    f, c = dataset.num_features, dataset.num_classes
    if name == 'mlp':
        return MLP(f, 64, c), 0.01
    if name == 'gcn':
        return GCN(f, 64, c), 0.01
    if name == 'gat':
        return GAT(f, 8, c), 0.005
    coupling = {'kuramoto': 1.0, 'k0': 0.0}[name]
    return KuramotoGNN(f, 64, c, coupling=coupling, time=8.0,
                       input_dropout=0.5, dropout=0.5, method='rk4',
                       step_size=1.0, heads=8), 0.01


def sync():
    if device.type == 'cuda':
        torch.cuda.synchronize()


def run(name, dataset, data, seed):
    torch_geometric.seed_everything(seed)
    model, lr = build(name, dataset)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    best_val = -1.0
    best = {}
    epoch_times, train_times = [], []
    for epoch in range(1, args.epochs + 1):
        sync()
        start = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        sync()
        train_times.append(time.perf_counter() - start)
        model.eval()
        with torch.no_grad():
            pred = model(data.x, data.edge_index).argmax(dim=-1)
        accs = [
            float((pred[m] == data.y[m]).float().mean())
            for m in [data.train_mask, data.val_mask, data.test_mask]
        ]
        sync()
        epoch_times.append(time.perf_counter() - start)
        if accs[1] > best_val:
            best_val = accs[1]
            best = dict(epoch=epoch, train=accs[0], val=accs[1], test=accs[2])
    return dict(
        dataset=dataset.name, model=name, seed=seed,
        params=sum(p.numel() for p in model.parameters()),
        best_epoch=best['epoch'], train_acc=best['train'],
        val_acc=best['val'], test_acc=best['test'],
        epoch_ms=1000 * statistics.median(epoch_times),
        train_step_ms=1000 * statistics.median(train_times),
        peak_mib=(torch.cuda.max_memory_allocated() / 2**20
                  if device.type == 'cuda' else None))


print(f'torch {torch.__version__}, torch_geometric '
      f'{torch_geometric.__version__} from {torch_geometric.__file__}, '
      f'device {device}' +
      (f' ({torch.cuda.get_device_name(device)})'
       if device.type == 'cuda' else ''), flush=True)
results = []
for ds_name in args.datasets:
    dataset = Planetoid(args.root, ds_name, transform=T.NormalizeFeatures())
    data = dataset[0].to(device)
    for name in args.models:
        for seed in args.seeds:
            r = run(name, dataset, data, seed)
            results.append(r)
            print(json.dumps(r), flush=True)
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=1)


def fmt(values, scale=100.0, digits=1):
    values = [scale * v for v in values]
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f'{statistics.mean(values):.{digits}f} ± {std:.{digits}f}'


print('\n| Dataset | Model | Parameters | Test acc. (%) | Val. acc. (%) '
      '| Epoch (ms) | Training step (ms) | Peak memory (MiB) |')
print('|---|---|---|---|---|---|---|---|')
for ds_name in args.datasets:
    for name in args.models:
        rs = [r for r in results if r['dataset'] == ds_name
              and r['model'] == name]
        peak = (f"{max(r['peak_mib'] for r in rs):.0f}"
                if rs[0]['peak_mib'] is not None else '-')
        print(f"| {ds_name} | {name} | {rs[0]['params']} "
              f"| {fmt([r['test_acc'] for r in rs])} "
              f"| {fmt([r['val_acc'] for r in rs])} "
              f"| {statistics.median(r['epoch_ms'] for r in rs):.1f} "
              f"| {statistics.median(r['train_step_ms'] for r in rs):.1f} "
              f"| {peak} |")
print(f'\n{len(args.seeds)} seeds per row (mean ± sample std); times are '
      'medians over runs of the per-run median.')
sys.exit(0)
