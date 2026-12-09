"""Accuracy and over-smoothing of KuramotoGNN vs. integration time or depth.

Trains on a Planetoid public split (Cora, CiteSeer or PubMed; protocol of
Figure 5 of the blog post) for each integration time T or depth L:
* `kuramoto`: KuramotoGNN with learned natural frequencies (Omega = X(0)).
* `kuramoto_omega0`: the same model with all natural frequencies set to
  zero. This removes both the differences between the nodes' frequencies
  and the input-dependent driving term Omega = X(0).
* `kuramoto_shared`: the same model with identical natural frequencies across
  nodes (the node-wise mean of X(0) per channel). With the sine coupling,
  this equals `kuramoto_omega0` plus a drift common to all nodes.
* `kuramoto_permuted`: the same model with natural frequencies given by a
  fixed random node permutation of X(0): heterogeneous frequencies with the
  distribution of X(0), but not tied to each node's own features.
* `diffusion`: the same model with zero natural frequencies and the coupling
  sin(x_j - x_i) replaced by x_j - x_i, i.e., graph diffusion with the same
  attention, encoder, decoder and solver (GRAND-l), which the paper relates
  to over-smoothing at long integration times.
* `diffusion_source`: the same diffusion model with the source term
  Omega = X(0), which keeps re-injecting each node's input without the
  oscillator coupling.
* `gcn`: GCNs with an increasing number of layers (64 hidden channels), the
  standard discrete-depth reference for over-smoothing. Deep GCNs are also
  hard to train, which these results do not separate from over-smoothing.
* `antisymmetric`: `AntiSymmetricConv` between a linear encoder and decoder,
  with `num_iters = L`, its default epsilon and gamma, and dropout 0.5 on
  the input and on the decoder input.
* `gcnii`: L layers of `GCN2Conv` (alpha = 0.1, theta = 0.5, shared weights,
  normalized) between linear input and output layers, trained under the same
  protocol as the other models (unlike `examples/gcn2_cora.py`).

For each run, the test accuracy and the over-smoothing measures of the
decoder input (see `common.smoothness`) are taken at the best validation
epoch. KuramotoGNN and diffusion use the sparse CSR input, which keeps the
memory of each forward solver stage constant in the number of edges; the depth
baselines take `data.edge_index`. Their backward pass forms the gradient w.r.t.
the attention coefficients as a dense N x N matrix (1.5 GB on PubMed; see
`other_datasets.py`).

Usage:
    python oversmoothing.py --out results/oversmoothing/runs.json
    python oversmoothing.py --dataset CiteSeer --models kuramoto gcnii \
        --out results/oversmoothing/citeseer.json
"""
import argparse
import json
import os
import os.path as osp
import statistics

import torch

from common import (
    AntiSymmetricNet,
    DeepGCN,
    GCNIINet,
    get_device,
    load_planetoid,
    make_diffusion,
    make_kuramoto,
    seed_everything,
    train_eval,
)

DEPTH_MODELS = {'gcn', 'antisymmetric', 'gcnii'}

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='Cora',
                    choices=['Cora', 'CiteSeer', 'PubMed'])
parser.add_argument(
    '--models', nargs='+',
    default=['kuramoto', 'kuramoto_omega0', 'diffusion', 'gcn'],
    choices=[
        'kuramoto', 'kuramoto_omega0', 'kuramoto_shared',
        'kuramoto_permuted', 'diffusion', 'diffusion_source', 'gcn',
        'antisymmetric', 'gcnii'
    ])
parser.add_argument('--times', type=float, nargs='+',
                    default=[1, 2, 4, 8, 16, 32, 64])
parser.add_argument('--depths', type=int, nargs='+',
                    default=[2, 4, 8, 16, 32, 64])
parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--out', type=str, required=True)
args = parser.parse_args()

device = get_device()
dataset, data, adj_t = load_planetoid(args.dataset, device)
print(f'device: {device}, dataset: {args.dataset}', flush=True)
os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)

records = []
for name in args.models:
    values = args.depths if name in DEPTH_MODELS else args.times
    for value in values:
        for seed in args.seeds:
            seed_everything(seed)
            if name == 'gcn':
                model = DeepGCN(dataset.num_features, 64, dataset.num_classes,
                                num_layers=int(value)).to(device)
                adj = data.edge_index
            elif name == 'antisymmetric':
                model = AntiSymmetricNet(dataset.num_features, 64,
                                         dataset.num_classes,
                                         num_iters=int(value)).to(device)
                adj = data.edge_index
            elif name == 'gcnii':
                # `examples/gcn2_cora.py` uses dropout 0.6, 1000 epochs, and
                # weight decay 0.01 on convs; here all models share the
                # project protocol (`train_eval`, dropout 0.5).
                model = GCNIINet(dataset.num_features, 64, dataset.num_classes,
                                 num_layers=int(value)).to(device)
                adj = data.edge_index
            elif name in ('diffusion', 'diffusion_source'):
                omega_mode = 'zero' if name == 'diffusion' else 'x0'
                model = make_diffusion(dataset, time=float(value),
                                       omega_mode=omega_mode)
                model, adj = model.to(device), adj_t
            elif name in ('kuramoto_shared', 'kuramoto_permuted'):
                model = make_kuramoto(dataset, time=float(value),
                                      omega_mode=name.split('_', 1)[1])
                model, adj = model.to(device), adj_t
            else:
                model = make_kuramoto(dataset, time=float(value),
                                      zero_omega=name == 'kuramoto_omega0')
                model, adj = model.to(device), adj_t
            try:
                res = train_eval(model, data, adj, epochs=args.epochs)
            except torch.cuda.OutOfMemoryError:
                res = dict(error='out of GPU memory')
            res.update(dataset=args.dataset, model=name, value=value,
                       seed=seed)
            records.append(res)
            print(json.dumps(res), flush=True)
            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            with open(args.out, 'w') as f:
                json.dump(records, f, indent=1)

print('\nmodel            T/layers  test acc (%)   Dirichlet   MAD    s/epoch')
for name in args.models:
    for value in (args.depths if name in DEPTH_MODELS else args.times):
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
