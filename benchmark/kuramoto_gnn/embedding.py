"""t-SNE embeddings of the decoder input of GCN and KuramotoGNN on Cora.

Trains on the Cora public split (protocol of `public_split.py`, seed 0), at a
shallow and a deep setting each:
* `gcn`: GCN with 2 and with 64 layers (64 hidden channels);
* `kuramoto_omega0`: KuramotoGNN with all natural frequencies set to zero,
  at T = 4 and T = 64;
* `kuramoto`: KuramotoGNN with learned natural frequencies, at T = 4 and
  T = 64.
The models are those of `oversmoothing.py`. Each keeps the weights of the
epoch with the best validation accuracy, and its decoder input is embedded in
two dimensions by t-SNE under the cosine distance, the distance that the MAD
averages. Nodes are colored by class.

Example:
    python embedding.py --out results/embedding
    python embedding.py --out results/embedding --replot
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
import torch

from common import (
    DeepGCN,
    get_device,
    load_cora,
    make_kuramoto,
    seed_everything,
    train_eval,
)

PANELS = [  # (model, shallow value, deep value, title)
    ('gcn', 2, 64, 'GCN'),
    ('kuramoto_omega0', 4, 64, 'KuramotoGNN, zero frequencies'),
    ('kuramoto', 4, 64, 'KuramotoGNN, learned frequencies'),
]
# Okabe-Ito colors, one per class:
CLASS_COLORS = ['#e69f00', '#56b4e9', '#009e73', '#f0e442', '#0072b2',
                '#d55e00', '#cc79a7']

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--perplexity', type=float, default=30.0)
parser.add_argument('--out', type=str, required=True)
parser.add_argument('--replot', action='store_true',
                    help='Only redraw the figure from saved embeddings')
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
npz_path = osp.join(args.out, 'embedding.npz')
json_path = osp.join(args.out, 'embedding.json')

if not args.replot:
    from sklearn.manifold import TSNE

    device = get_device()
    dataset, data, _ = load_cora(device)
    print(f'device: {device}, threads: {torch.get_num_threads()}', flush=True)
    records, coords = [], {}
    for name, *values, _ in PANELS:
        for value in values:
            seed_everything(args.seed)
            if name == 'gcn':
                model = DeepGCN(dataset.num_features, 64, dataset.num_classes,
                                num_layers=value)
            else:
                model = make_kuramoto(dataset, time=float(value),
                                      zero_omega=name == 'kuramoto_omega0')
            model = model.to(device)
            res = train_eval(model, data, data.edge_index, epochs=args.epochs,
                             restore_best=True)
            model.eval()
            with torch.no_grad():
                out, h = model(data.x, data.edge_index)
            # Check that these are the weights of the selected epoch:
            pred = out.argmax(dim=-1)[data.test_mask]
            res['test_restored'] = (
                pred == data.y[data.test_mask]).float().mean().item()
            h = h.double().cpu().numpy()
            tsne = TSNE(n_components=2, perplexity=args.perplexity,
                        metric='cosine', init='pca', random_state=args.seed)
            coords[f'{name}_{value}'] = tsne.fit_transform(h).astype(
                np.float32)
            res.update(model=name, value=value, seed=args.seed,
                       kl_divergence=float(tsne.kl_divergence_))
            records.append(res)
            print(json.dumps(res), flush=True)
    np.savez_compressed(npz_path, y=data.y.cpu().numpy(), **coords)
    with open(json_path, 'w') as f:
        json.dump(records, f, indent=1)

saved = np.load(npz_path)
with open(json_path) as f:
    records = {(r['model'], r['value']): r for r in json.load(f)}

from plot_style import TEXT_SECONDARY, setup  # noqa: E402

plt = setup()
fig, axes = plt.subplots(2, 3, figsize=(7.5, 5.7))
y = saved['y']
for col, (name, *values, title) in enumerate(PANELS):
    for row, value in enumerate(values):
        ax = axes[row, col]
        xy = saved[f'{name}_{value}']
        r = records[name, value]
        for c, color in enumerate(CLASS_COLORS):
            ax.scatter(xy[y == c, 0], xy[y == c, 1], s=2, color=color,
                       linewidths=0, rasterized=True)
        depth = f'{value} layers' if name == 'gcn' else f'T = {value}'
        ax.set_title(f'{title}\n{depth}: test {100 * r["test"]:.1f}%, '
                     f'MAD {r["mad"]:.2f}', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_visible(False)
        ax.set_aspect('equal', adjustable='datalim')
handles = [
    plt.Line2D([], [], marker='o', linestyle='', markersize=5, color=color,
               markeredgewidth=0, label=f'class {c}')
    for c, color in enumerate(CLASS_COLORS)
]
fig.legend(handles=handles, loc='lower center', ncol=7, fontsize=8,
           handletextpad=0.1, columnspacing=1.0, labelcolor=TEXT_SECONDARY)
fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.5)
fig.savefig(osp.join(args.out, 'embedding.png'), dpi=150)
print('wrote', osp.join(args.out, 'embedding.png'))
