"""Accuracy and over-smoothing of KuramotoGNN vs. integration time.

Trains on the Cora public split (protocol of Figure 3 of the blog post) for
each value of T:
* `kuramoto`: KuramotoGNN with learned natural frequencies (Omega = X(0)).
* `kuramoto_omega0`: the same model with all natural frequencies set to
  zero, which removes frequency synchronization and leaves only phase
  synchronization, the regime the paper relates to over-smoothing.
* `diffusion`: the same model with zero natural frequencies and the coupling
  sin(x_j - x_i) replaced by x_j - x_i, i.e., graph diffusion with the same
  attention, encoder, decoder and solver (GRAND-l), which over-smooths as T
  grows.
* `gcn`: GCNs with an increasing number of layers (64 hidden channels), the
  standard discrete-depth reference for over-smoothing. Deep GCNs are also
  hard to train, which these results do not separate from over-smoothing.

For each run, the test accuracy and the over-smoothing measures of the
decoder input (see `common.smoothness`) are taken at the best validation
epoch. KuramotoGNN uses the sparse CSR input, which keeps memory constant in
the number of edges per solver stage.

Example:
    python oversmoothing.py --out results/oversmoothing/runs.json
"""
import argparse
import json
import os
import os.path as osp
import statistics

import torch

from common import (
    DeepGCN,
    get_device,
    load_cora,
    make_diffusion,
    make_kuramoto,
    seed_everything,
    train_eval,
)

parser = argparse.ArgumentParser()
parser.add_argument(
    '--models', nargs='+',
    default=['kuramoto', 'kuramoto_omega0', 'diffusion', 'gcn'],
    choices=['kuramoto', 'kuramoto_omega0', 'diffusion', 'gcn'])
parser.add_argument('--times', type=float, nargs='+',
                    default=[1, 2, 4, 8, 16, 32, 64])
parser.add_argument('--depths', type=int, nargs='+',
                    default=[2, 4, 8, 16, 32, 64])
parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--out', type=str, required=True)
args = parser.parse_args()

device = get_device()
dataset, data, adj_t = load_cora(device)
print(f'device: {device}', flush=True)
os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)

records = []
for name in args.models:
    values = args.depths if name == 'gcn' else args.times
    for value in values:
        for seed in args.seeds:
            seed_everything(seed)
            if name == 'gcn':
                model = DeepGCN(dataset.num_features, 64, dataset.num_classes,
                                num_layers=int(value)).to(device)
                adj = data.edge_index
            elif name == 'diffusion':
                model = make_diffusion(dataset, time=float(value))
                model, adj = model.to(device), adj_t
            else:
                model = make_kuramoto(dataset, time=float(value),
                                      zero_omega=name == 'kuramoto_omega0')
                model, adj = model.to(device), adj_t
            try:
                res = train_eval(model, data, adj, epochs=args.epochs)
            except torch.cuda.OutOfMemoryError:
                res = dict(error='out of GPU memory')
            res.update(model=name, value=value, seed=seed)
            records.append(res)
            print(json.dumps(res), flush=True)
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            with open(args.out, 'w') as f:
                json.dump(records, f, indent=1)

print('\nmodel            T/layers  test acc (%)   Dirichlet   MAD    s/epoch')
for name in args.models:
    for value in (args.depths if name == 'gcn' else args.times):
        runs = [r for r in records
                if r['model'] == name and r['value'] == value and
                'error' not in r]
        if not runs:
            print(f'{name:16s} {value:8g}  (failed)')
            continue
        acc = [100 * r['test'] for r in runs]
        std = statistics.stdev(acc) if len(acc) > 1 else 0.0
        dirichlet = statistics.mean(r['dirichlet'] for r in runs)
        mad = statistics.mean(r['mad'] for r in runs)
        sec = statistics.mean(r['time_per_epoch'] for r in runs)
        print(f'{name:16s} {value:8g}  {statistics.mean(acc):5.1f} ± '
              f'{std:3.1f}    {dirichlet:9.2e}  {mad:5.3f}  {sec:6.3f}')
