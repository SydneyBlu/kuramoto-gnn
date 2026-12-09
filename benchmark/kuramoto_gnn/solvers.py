"""Solver, stiffness and efficiency study of KuramotoGNN on Cora.

Uses the configuration of Figure 5 of the blog post unless noted:
* `methods`: Euler and RK4 at several step sizes and adaptive `dopri5` (with
  the official tolerances) at T = 8: test accuracy, time per epoch, and ODE
  function evaluations (NFE) per forward pass. Uses `edge_index` inputs.
* `stiffness`: `normalize_over="source"` (the official Cora setting), whose
  coefficients may sum to much more than one per node, with Euler at several
  step sizes and T in {4, 8}, for each seed.
* `layouts`: time per training step and peak GPU memory of `edge_index` vs.
  sparse CSR inputs (and time per step on the CPU).
* `adjoint`: peak GPU memory and time per training step of direct vs. adjoint
  backpropagation (RK4, step size 1) for growing T.

Example:
    python solvers.py --out results/solvers/solvers.json
"""
import argparse
import json
import math
import os
import os.path as osp
import time
from itertools import product

import torch
import torch.nn.functional as F

from common import (
    get_device,
    load_cora,
    make_kuramoto,
    seed_everything,
    train_eval,
)

parser = argparse.ArgumentParser()
PART_NAMES = ['layouts', 'adjoint', 'stiffness', 'methods']
parser.add_argument('--parts', nargs='+', default=PART_NAMES,
                    choices=PART_NAMES)
parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
parser.add_argument('--cpu_threads', type=int, default=4)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--out', type=str, required=True)
args = parser.parse_args()
os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)

device = get_device()
dataset, data, adj_t = load_cora(device)
OFFICIAL_TOL = 821.9773048827274  # `tol_scale` of the official Cora setup.
results = {}


def save():
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=1)


def count_nfe(model):
    counter = [0]
    coupling = model.conv._coupling

    def counted(*a, **k):
        counter[0] += 1
        return coupling(*a, **k)

    model.conv._coupling = counted
    return counter


def train_step_cost(model, data, adj, steps=5):
    r"""Median time and peak memory (on GPUs) of a training step."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    times = []
    if data.x.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for _ in range(steps + 1):  # The first step is a warm-up.
        start = time.perf_counter()
        optimizer.zero_grad()
        out, _ = model(data.x, adj)
        F.cross_entropy(out[data.train_mask],
                        data.y[data.train_mask]).backward()
        optimizer.step()
        if data.x.is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    peak = (torch.cuda.max_memory_allocated() / 2**20
            if data.x.is_cuda else float('nan'))
    return sorted(times[1:])[len(times[1:]) // 2], peak


def record(part, row):
    results.setdefault(part, []).append(row)
    print(json.dumps(row), flush=True)
    save()  # After every row, so a time-out loses at most one run.


def methods():
    configs = [('euler', 1.0), ('euler', 0.5), ('euler', 0.25), ('rk4', 1.0),
               ('rk4', 0.5), ('dopri5', None)]
    for method, step in configs:
        for seed in args.seeds:
            seed_everything(seed)
            kwargs = dict(method=method)
            if step is None:
                kwargs['solver_kwargs'] = dict(rtol=OFFICIAL_TOL * 1e-9,
                                               atol=OFFICIAL_TOL * 1e-7)
            else:
                kwargs['step_size'] = step
            model = make_kuramoto(dataset, time=8.0, **kwargs).to(device)
            counter = count_nfe(model)
            res = train_eval(model, data, data.edge_index,
                             epochs=args.epochs)
            model.eval()
            counter[0] = 0
            with torch.no_grad():
                model(data.x, data.edge_index)
            res.update(method=method, step_size=step, seed=seed,
                       nfe=counter[0])
            record('methods', res)


def stiffness():
    for normalization in ['softmax', 'squareplus']:
        for T in [4.0, 8.0]:
            for step, seed in product([1.0, 0.5, 0.25, 0.1], args.seeds):
                seed_everything(seed)
                model = make_kuramoto(dataset, time=T, method='euler',
                                      step_size=step, normalize_over='source',
                                      normalization=normalization).to(device)
                res = train_eval(model, data, adj_t, epochs=args.epochs)
                res.update(normalization=normalization, time=T,
                           step_size=step, seed=seed,
                           diverged=not math.isfinite(res['final_loss']))
                record('stiffness', res)


def layouts():
    devices = [device] + ([torch.device('cpu')] if device.type == 'cuda'
                          else [])
    for dev in devices:
        if dev.type == 'cpu':
            torch.set_num_threads(args.cpu_threads)
        d = data.clone().to(dev)  # `Data.to` moves in place.
        inputs = {'edge_index': d.edge_index, 'csr': adj_t.to(dev)}
        for T in ([8.0, 32.0] if dev.type == 'cuda' else [8.0]):
            for layout, adj in inputs.items():
                seed_everything(0)
                model = make_kuramoto(dataset, time=T).to(dev)
                res = dict(device=dev.type, time=T, layout=layout)
                try:
                    sec, peak = train_step_cost(model, d, adj)
                    res.update(sec_per_step=sec, peak_mib=peak)
                except Exception as e:  # E.g., out of GPU memory.
                    res.update(error=f'{type(e).__name__}: {e}'[:200])
                record('layouts', res)
                del model
                if dev.type == 'cuda':
                    torch.cuda.empty_cache()


def adjoint():
    if device.type != 'cuda':
        return
    for T in [8.0, 16.0, 32.0, 64.0]:
        for use_adjoint in [False, True]:
            seed_everything(0)
            model = make_kuramoto(dataset, time=T,
                                  adjoint=use_adjoint).to(device)
            res = dict(time=T, adjoint=use_adjoint)
            try:
                sec, peak = train_step_cost(model, data, adj_t)
                res.update(sec_per_step=sec, peak_mib=peak)
            except Exception as e:  # E.g., out of GPU memory.
                res.update(error=f'{type(e).__name__}: {e}'[:200])
            record('adjoint', res)
            del model
            torch.cuda.empty_cache()


PARTS = dict(methods=methods, stiffness=stiffness, layouts=layouts,
             adjoint=adjoint)
for part in args.parts:  # In the given order.
    PARTS[part]()
print('done')
