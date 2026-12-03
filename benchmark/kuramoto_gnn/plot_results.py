"""Figure of the over-smoothing experiment (`oversmoothing.py`).

Plots test accuracy, the Dirichlet energy and the MAD of the decoder input
(mean and standard deviation over seeds) against the integration time T of
KuramotoGNN and the number of layers of GCN, and prints the numbers.

Example:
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
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
ticks = sorted({value for _, value in summary})
for ax, (key, title, _) in zip(axes, METRICS):
    ends = []
    for name, (color, marker, label) in SERIES.items():
        points = [(v, summary[n, v][key]) for n, v in summary if n == name]
        if not points:
            continue
        xs = [v for v, _ in points]
        mean = [m for _, (m, _) in points]
        std = [s for _, (_, s) in points]
        ax.fill_between(xs, [m - s for m, s in zip(mean, std)],
                        [m + s for m, s in zip(mean, std)], color=color,
                        alpha=0.15, linewidth=0)
        ax.plot(xs, mean, color=color, marker=marker, label=label)
        ends.append((xs[-1], mean[-1], label.replace('KuramotoGNN, ', '')))
    ax.set_xscale('log', base=2)
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.minorticks_off()
    ax.set_title(title)
    ax.set_xlabel('T (KuramotoGNN) or layers (GCN)')
    if key == 'dirichlet':
        ax.set_yscale('log')
    elif key == 'mad':
        ax.set_ylim(bottom=0)
        # Direct labels on the rightmost panel, which has room to its right:
        low, high = ax.get_ylim()
        label_ends(ax, ends, 0.07 * (high - low))
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3,
           bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 0.88, 0.9))
fig.savefig(args.out, dpi=150)
print('wrote', args.out)
