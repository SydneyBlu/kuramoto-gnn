"""Ablation of the five settings in which the two PyG configurations of
`compare_official.py` differ, on the official Cora setup (10 random splits).

`compare_official.py` compares the official options (mean-field coupling,
squareplus, normalization over source nodes, clamped X(0), detached natural
frequencies) with the paper equation (exact coupling, softmax, normalization
over target nodes, no clamp, gradients through the natural frequencies),
which differ in all five settings at once. Starting from the paper equation,
this script changes one setting at a time to its official value, and also
trains the official options with exact instead of mean-field coupling.
Everything else follows `compare_official.py`, whose functions it reuses:
the official best Cora parameters with `dopri5`, the same splits, the same
initialization (copied from the official model) and the same dropout masks
per run, so that all configurations can be compared split by split.

Example:
    python ablation.py --official_src \
        ~/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach/src \
        --out results/ablation/ablation.jsonl
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch

from torch_geometric.contrib.nn.models import KuramotoGNN

PAPER = dict(mean_field=False, normalization='softmax',
             normalize_over='target', clamp=False, detach_omega=False)
OFFICIAL = dict(mean_field=True, normalization='squareplus',
                normalize_over='source', clamp=True, detach_omega=True)
CONFIGS = {'paper': PAPER}
for key in PAPER:
    CONFIGS[f'paper+{key}'] = {**PAPER, key: OFFICIAL[key]}
CONFIGS['official-mean_field'] = {**OFFICIAL, 'mean_field': False}

parser = argparse.ArgumentParser()
parser.add_argument('--official_src', type=str, required=True)
parser.add_argument('--configs', nargs='+', default=list(CONFIGS),
                    choices=list(CONFIGS))
parser.add_argument('--runs', type=int, default=10)
parser.add_argument('--first_run', type=int, default=0)
parser.add_argument('--threads', type=int, default=1)
parser.add_argument('--epochs', type=int, default=None,
                    help='Defaults to the official best parameters')
parser.add_argument('--out', type=str, required=True)
args = parser.parse_args()
os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)

# `compare_official` parses its arguments on import; give it the defaults
# of the comparison (Cora, T = 8, K = 0.9, 16 hidden channels, seed 0):
argv, sys.argv = sys.argv, [
    'compare_official.py', '--official_src', args.official_src,
    '--threads', str(args.threads)
]
import compare_official as cmp  # noqa: E402

sys.argv = argv
from GNN import GNN  # noqa: E402

from data import get_dataset, set_train_val_test_split  # noqa: E402


def make_model(opt, dataset, config):
    # The same arguments as `compare_official.make_pyg_model`:
    return KuramotoGNN(
        dataset.num_features,
        opt['hidden_dim'],
        dataset.num_classes,
        coupling=opt['coupling_strength'],
        time=opt['time'],
        input_dropout=opt['input_dropout'],
        dropout=opt['dropout'],
        method=opt['method'],
        heads=opt['heads'],
        attention_channels=opt['attention_dim'],
        add_self_loops=opt['self_loop_weight'] > 0,
        adjoint=opt['adjoint'],
        solver_kwargs=dict(rtol=opt['tol_scale'] * 1e-9,
                           atol=opt['tol_scale'] * 1e-7),
        **config,
    )


opt = cmp.make_opt()
epochs = args.epochs or opt['epoch']
dataset = get_dataset(opt, cmp.args.data_root, opt['not_lcc'])
data = dataset.data
edge_index = data.edge_index.flip([0])  # See `compare_official.main`.
print(f'configs: {args.configs}, runs {args.first_run}..'
      f'{args.first_run + args.runs - 1}, epochs {epochs}', flush=True)

with open(args.out, 'a') as f:
    for run in range(args.first_run, args.first_run + args.runs):
        split_seed = np.random.RandomState(cmp.args.seed + run).randint(
            0, 1000)
        data = set_train_val_test_split(split_seed, data,
                                        num_development=1500,
                                        num_per_class=opt['split_rate'])
        torch.manual_seed(cmp.args.seed + run)
        official = GNN(opt, dataset)  # Only for its initialization.
        for name in args.configs:
            model = make_model(opt, dataset, CONFIGS[name])
            cmp.copy_weights(official, model)
            start = time.perf_counter()
            acc, losses = cmp.train_and_test(
                model, lambda m, data=data: m(data.x, edge_index), data, opt,
                epochs, run)
            row = dict(config=name, run=run, split_seed=int(split_seed),
                       test=acc, seconds=time.perf_counter() - start,
                       final_loss=losses[-1], epochs_run=len(losses),
                       **CONFIGS[name])
            f.write(json.dumps(row) + '\n')
            f.flush()
            print(json.dumps(row), flush=True)
