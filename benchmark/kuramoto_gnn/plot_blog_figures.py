"""Figures of the blog post that replace its former Tables 2-4.

* `baselines.png`: test accuracy on the Cora public split per seed, with the
  mean and sample standard deviation, of the models of `public_split.py`
  (job A logs `table2_*.log`).
* `official.png`: (a) per-split test accuracy of PyG's KuramotoGNN vs. the
  official code under the official setup (the table of `README.md`), and
  (b) the one-at-a-time ablation of the official settings (`ablation.py`;
  jobs A and B), as per-split differences from the paper equation.

Example (from this directory):
    python plot_blog_figures.py --out results/blog
"""
import argparse
import json
import os
import os.path as osp
import re
import statistics

from plot_style import SERIES, TEXT, TEXT_SECONDARY, setup

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=str, required=True)
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
HERE = osp.dirname(osp.abspath(__file__))
RESULTS = osp.join(HERE, 'results')
GAT_COLOR = '#8e6bd0'  # Not one of the models of `plot_style.SERIES`.

plt = setup()

# Baselines on the public split:
MODELS = [  # (log, label, color)
    ('gcn16', 'GCN, 2 layers, 16 hidden', SERIES['gcn'][0]),
    ('gcn64', 'GCN, 2 layers, 64 hidden', SERIES['gcn'][0]),
    ('gat', 'GAT, 8 heads × 8 hidden', GAT_COLOR),
    ('kuramoto', 'KuramotoGNN, T = 8', SERIES['kuramoto'][0]),
]
fig, ax = plt.subplots(figsize=(6.4, 2.3))
for i, (log, label, color) in enumerate(MODELS):
    with open(osp.join(RESULTS, 'sherlock_A', f'table2_{log}.log')) as f:
        accs = [float(a) for a in re.findall(r'seed=\d+ test=([\d.]+)',
                                             f.read())]
    assert len(accs) == 3, log
    mean, std = statistics.mean(accs), statistics.stdev(accs)
    y = len(MODELS) - 1 - i
    ax.errorbar(mean, y, xerr=std, color=color, capsize=0, linewidth=1.6,
                marker='o', markersize=7, zorder=3)
    ax.scatter(accs, [y] * 3, s=16, facecolors='white', edgecolors=color,
               linewidths=1.0, zorder=4)
    ax.annotate(f'{mean:.1f} ± {std:.1f}', (84.3, y), va='center',
                fontsize=8, color=TEXT, annotation_clip=False)
    print(f'{label}: {accs} -> {mean:.1f} ± {std:.1f}')
ax.set_yticks(range(len(MODELS)), [m[1] for m in reversed(MODELS)])
ax.set_xlim(80, 84)
ax.set_ylim(-0.6, len(MODELS) - 0.4)
ax.grid(axis='x')
ax.grid(axis='y', visible=False)
ax.set_xlabel('Test accuracy (%): seeds (open circles), mean ± sample std')
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
fig.tight_layout(rect=(0, 0, 0.88, 1))
fig.savefig(osp.join(args.out, 'baselines.png'), dpi=150)
plt.close(fig)

# Official setup: per-split accuracies of README.md.
with open(osp.join(HERE, 'README.md')) as f:
    rows = re.findall(
        r'^\| (\d+) \| \d+ \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|', f.read(),
        flags=re.M)
assert len(rows) == 10, rows
official = [float(r[1]) for r in rows]
pyg_official = [float(r[2]) for r in rows]
pyg_paper = [float(r[3]) for r in rows]


def load(path):
    with open(osp.join(RESULTS, path)) as f:
        return [json.loads(line) for line in f if line.strip()]


runs = load('sherlock_A/results/ablation/fast.jsonl')
runs += load('sherlock_B/results/ablation/official-mean_field.jsonl')
runs += load('sherlock_B/results/ablation/paper+normalize_over.jsonl')
acc = {}
for r in runs:
    acc.setdefault(r['config'], {})[r['run']] = 100 * r['test']
paper = [acc['paper'][i] for i in range(10)]
# The paper configuration reproduces the PyG column of README.md:
assert max(abs(a - b) for a, b in zip(paper, pyg_paper)) < 0.01
acc['official'] = dict(enumerate(pyg_official))
ABLATION = [  # (config, label)
    ('paper+mean_field', '+ mean-field coupling'),
    ('paper+normalization', '+ squareplus'),
    ('paper+clamp', '+ clamped X(0)'),
    ('paper+detach_omega', '+ detached Ω'),
    ('paper+normalize_over', '+ normalization over sources'),
    ('official-mean_field', 'official options, exact coupling'),
    ('official', 'official options'),
]

# Both panels have the same height and top; (a) is square so that its
# diagonal is y = x, and (b) is placed after its tick labels are measured.
W, H, BOTTOM, SIDE = 9.6, 3.6, 0.62, 2.55  # Inches.
fig = plt.figure(figsize=(W, H))
ax1 = fig.add_axes((0.62 / W, BOTTOM / H, SIDE / W, SIDE / H))
ax2 = fig.add_axes((0.5, BOTTOM / H, 0.4, SIDE / H))
color, reference = SERIES['kuramoto'][0], '#5c5c5c'
ax1.plot([76.5, 84.5], [76.5, 84.5], color=TEXT_SECONDARY, linewidth=0.8,
         linestyle='--', zorder=1)
ax1.scatter(official, pyg_paper, s=30, color=color, marker='o',
            edgecolors='white', linewidths=0.8, zorder=3,
            label='PyG, paper equation')
ax1.scatter(official, pyg_official, s=30, color=reference, marker='s',
            edgecolors='white', linewidths=0.8, zorder=3,
            label='PyG, official options')
ax1.set_xlim(76.5, 84.5)
ax1.set_ylim(76.5, 84.5)
ax1.grid(axis='x')
ax1.set_xlabel('Official code: test accuracy (%)')
ax1.set_ylabel('PyG: test accuracy (%)')
ax1.set_title('(a) Test accuracy on the 10 splits')
ax1.legend(loc='lower right', fontsize=8, handletextpad=0.2)

for i, (config, label) in enumerate(ABLATION):
    deltas = [acc[config][s] - paper[s] for s in range(10)]
    mean = statistics.mean(deltas)
    better = sum(d > 0 for d in deltas)
    worse = sum(d < 0 for d in deltas)
    y = len(ABLATION) - 1 - i
    ax2.barh(y, mean, height=0.55, color=color, alpha=0.35, linewidth=0)
    ax2.scatter(deltas, [y] * 10, s=12, color=color, edgecolors='white',
                linewidths=0.5, zorder=3)
    ax2.annotate(f'{mean:+.2f}'.replace('-', '\u2212'), (1.03, y),
                 xycoords=('axes fraction', 'data'), va='center',
                 fontsize=8.5, color=TEXT, annotation_clip=False)
    print(f'{label}: mean {mean:+.2f} ({min(deltas):+.2f} to '
          f'{max(deltas):+.2f}), {better} better, {worse} worse')
ax2.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
ax2.axhline(1.5, color=TEXT_SECONDARY, linewidth=0.5, linestyle=':')
ax2.set_yticks(range(len(ABLATION)), [a[1] for a in reversed(ABLATION)])
ax2.set_xlim(-8, 1.6)
ax2.set_ylim(-0.6, len(ABLATION) - 0.4)
ax2.grid(axis='x')
ax2.grid(axis='y', visible=False)
ax2.tick_params(axis='y', length=0)
ax2.spines['left'].set_visible(False)
ax2.set_xlabel('Change in test accuracy (points): splits (dots), mean (bar)')
ax2.set_title('(b) Changing official settings')
fig.canvas.draw()
labels = max(t.get_window_extent(fig.canvas.get_renderer()).width
             for t in ax2.get_yticklabels()) / fig.dpi
left = 0.62 + SIDE + 0.55 + labels
ax2.set_position((left / W, BOTTOM / H, (W - left - 0.6) / W, SIDE / H))
fig.savefig(osp.join(args.out, 'official.png'), dpi=150)
print('wrote', args.out)
