"""Figure of the over-smoothing experiment (`oversmoothing.py`).

Plots test accuracy, the Dirichlet energy and the MAD of the decoder input
(mean over seeds, with a band spanning their range) against the integration
time T of KuramotoGNN and diffusion and the depth L of GCN, Anti-Symmetric
DGN and GCNII, and prints the numbers (mean and standard deviation over
seeds). Adds the dataset name as figure title for datasets other than Cora.

Usage:
    python plot_results.py results/oversmoothing/*.json \
        --out results/oversmoothing/oversmoothing.png
"""
import argparse
import json
import statistics

from plot_style import SERIES, label_ends, setup

parser = argparse.ArgumentParser()
parser.add_argument('runs', nargs='+', help='JSON files of oversmoothing.py')
parser.add_argument('--out', type=str, required=True)
args = parser.parse_args()

records = []
for path in args.runs:
    with open(path) as f:
        records += [r for r in json.load(f) if 'error' not in r]

datasets = sorted({r.get('dataset', 'Cora') for r in records})
if len(datasets) > 1:
    raise ValueError(f'Input files mix datasets: {", ".join(datasets)}')
dataset = datasets[0] if datasets else 'Cora'

METRICS = [('test', 'Test accuracy (%)', 100.0),
           ('dirichlet', 'Dirichlet energy of the decoder input', 1.0),
           ('mad', 'MAD of the decoder input', 1.0)]
summary = {}
for name in SERIES:
    values = sorted({r['value'] for r in records if r['model'] == name})
    for value in values:
        runs = [r for r in records
                if r['model'] == name and r['value'] == value]
        row = {}
        for key, _, scale in METRICS:
            xs = [scale * r[key] for r in runs]
            row[key] = (statistics.mean(xs),
                        statistics.stdev(xs) if len(xs) > 1 else 0.0)
            row[key, 'range'] = (min(xs), max(xs))
        row['seeds'] = len(runs)
        row['sec'] = statistics.mean(r['time_per_epoch'] for r in runs)
        summary[name, value] = row

print('model            T/L  seeds  test acc (%)  Dirichlet          MAD'
      '              s/epoch')
for (name, value), row in summary.items():
    print(f'{name:16s} {value:3g}  {row["seeds"]:5d}  '
          f'{row["test"][0]:5.1f} ± {row["test"][1]:3.1f}   '
          f'{row["dirichlet"][0]:.2e} ± {row["dirichlet"][1]:.1e}  '
          f'{row["mad"][0]:.3f} ± {row["mad"][1]:.3f}  {row["sec"]:.3f}')

plt = setup()
show_title = dataset != 'Cora'
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7 if show_title else 3.4))
ticks = sorted({value for _, value in summary})
has_deep = any(n in {'antisymmetric', 'gcnii'} for n, _ in summary)
xlabel = ('T (continuous) or depth L'
          if has_deep else 'T (KuramotoGNN) or layers (GCN)')
for ax, (key, title, _) in zip(axes, METRICS):
    ends = []
    for name, (color, marker, label) in SERIES.items():
        rows = [(v, summary[n, v]) for n, v in summary if n == name]
        if not rows:
            continue
        xs = [v for v, _ in rows]
        mean = [row[key][0] for _, row in rows]
        # The band spans the seeds' range, which stays positive on the
        # logarithmic axis (mean - std does not for deep GCNs):
        ax.fill_between(xs, [row[key, 'range'][0] for _, row in rows],
                        [row[key, 'range'][1] for _, row in rows],
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, mean, color=color, marker=marker, label=label)
        ends.append((xs[-1], mean[-1], label.replace('KuramotoGNN, ', '')))
    ax.set_xscale('log', base=2)
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.minorticks_off()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    if key == 'dirichlet':
        ax.set_yscale('log')
    elif key == 'mad':
        ax.set_ylim(bottom=0)
        # Direct labels on the rightmost panel, which has room to its right:
        low, high = ax.get_ylim()
        label_ends(ax, ends, 0.07 * (high - low))
if show_title:
    fig.suptitle(dataset, y=0.98, fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               ncol=3, bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=(0, 0, 0.86, 0.83))
else:
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
               ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 0.86, 0.9))
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
