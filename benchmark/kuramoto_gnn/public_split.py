"""Reproduces Figure 3 of the blog post: Cora, Planetoid public split.

Protocol: row-normalized features (`NormalizeFeatures`), the fixed public
split (140 / 500 / 1000 nodes), 200 epochs of Adam (lr 0.01, weight decay
5e-4 on all parameters), and test accuracy at the epoch with the best
validation accuracy (first such epoch). Each run seeds `random`, `numpy` and
`torch` with its seed before building the model.

* `--model kuramoto` runs `examples/contrib/kuramoto_gnn.py` unchanged
  (64 hidden channels, 8 heads, K = 1, T = 8, RK4 with step size 1, input and
  output dropout 0.5).
* `--model gcn` trains a 2-layer GCN with dropout 0.5 on the input and hidden
  features (16 hidden channels by default).
* `--model gat` trains the 2-layer GAT of `examples/gat.py` (8 heads with 8
  hidden channels each, dropout 0.6, lr 0.005), i.e., 64 hidden features.

Example:
    python public_split.py --model kuramoto --seeds 0 1 2
    python public_split.py --model gcn --seeds 0 1 2 --hidden_channels 16
    python public_split.py --model gat --seeds 0 1 2
"""
import argparse
import contextlib
import io
import os.path as osp
import random
import re
import runpy
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv, GCNConv

ROOT = osp.join(osp.dirname(osp.realpath(__file__)), '..', '..')

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['kuramoto', 'gcn', 'gat'],
                    required=True)
parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
parser.add_argument('--hidden_channels', type=int, default=16,
                    help='Hidden channels of the GCN baseline')
parser.add_argument('--threads', type=int, default=None)
args = parser.parse_args()
if args.threads is not None:
    torch.set_num_threads(args.threads)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_kuramoto(seed):
    seed_everything(seed)
    example = osp.join(ROOT, 'examples', 'contrib', 'kuramoto_gnn.py')
    argv, sys.argv = sys.argv, [example]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(example, run_name='__main__')
    finally:
        sys.argv = argv
    last = [line for line in buf.getvalue().splitlines()
            if line.startswith('Epoch:')][-1]
    return float(re.search(r'Test: ([0-9.]+)', last).group(1))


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


def run_baseline(seed):
    seed_everything(seed)
    path = osp.join(ROOT, 'data', 'Planetoid')
    dataset = Planetoid(path, 'Cora', transform=T.NormalizeFeatures())
    data = dataset[0]
    if args.model == 'gcn':
        model = GCN(dataset.num_features, args.hidden_channels,
                    dataset.num_classes)
        lr = 0.01
    else:
        model = GAT(dataset.num_features, 8, dataset.num_classes)
        lr = 0.005
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=5e-4)
    best_val_acc = test_acc = 0.0
    for _ in range(200):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(data.x, data.edge_index).argmax(dim=-1)
        val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float()
        tmp_test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float()
        if val_acc.mean() > best_val_acc:
            best_val_acc = val_acc.mean().item()
            test_acc = tmp_test_acc.mean().item()
    return test_acc


name = {
    'kuramoto': 'KuramotoGNN',
    'gcn': f'GCN ({args.hidden_channels} hidden)',
    'gat': 'GAT (8 heads x 8 hidden)',
}[args.model]
accs = []
for seed in args.seeds:
    start = time.time()
    acc = (run_kuramoto(seed) if args.model == 'kuramoto' else
           run_baseline(seed))
    accs.append(100 * acc)
    print(f'{name} seed={seed} test={100 * acc:.1f} '
          f'({time.time() - start:.0f}s)', flush=True)
std = statistics.stdev(accs) if len(accs) > 1 else 0.0
print(f'{name}: {statistics.mean(accs):.1f} ± {std:.1f} '
      f'(mean ± sample std over {len(accs)} seeds)')
