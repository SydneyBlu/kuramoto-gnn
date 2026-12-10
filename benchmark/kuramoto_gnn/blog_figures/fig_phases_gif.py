"""Draw blog Figure 8 (synchronization.gif): one channel's phases over time, per class.

Same data and frames as ``synchronization.py --plot_only`` on the sherlock_D
grid-0.25 run (65 frames, t = 0 .. 16), redrawn for the blog:

* one shared horizontal scale for both panels (1.05 x the largest per-frame
  99.5th percentile of |phase - mean| of either model), so the panels can be
  compared directly and no frame loses more than 0.5% of its points;
* the takeaway, the model and channel selection, and the clipping stated in
  the frame;
* the blog's figure style (Lato, the Figure 7 colors for the two models).

Input: ``phases_grid025.npz`` (made from the run's trajectories.pt by
``pt_numpy.py``) and ``metrics.json``. The vertical jitter of the dots within
each class row comes from a seeded numpy generator, so dot heights differ
from the run-time ``phases.gif``; positions along the phase axis are the
saved data.
"""
import argparse
import json
import os
import os.path as osp

import numpy as np

import viz_style as vs

HERE = osp.dirname(osp.abspath(__file__))
RUN_DIR = osp.join(osp.dirname(HERE),
                   'results/sherlock_D/results/synchronization_grid025')

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument('--run-dir', default=RUN_DIR,
                    help='directory with phases_grid025.npz and metrics.json')
parser.add_argument('--out', default=os.environ.get('FIG_OUT', '.'),
                    help='output directory (default: $FIG_OUT, else the current directory)')
parser.add_argument('--dpi', type=float, default=125)
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

saved = np.load(osp.join(args.run_dir, 'phases_grid025.npz'), allow_pickle=False)
with open(osp.join(args.run_dir, 'metrics.json')) as f:
    metrics = json.load(f)
y, grid = saved['y'], [float(t) for t in saved['time']]
assert len(grid) == 65 and grid[-1] == 16.0, grid

names = ['learned', 'zero']
labels = {'learned': 'learned frequencies', 'zero': 'zero frequencies'}
colors = {'learned': vs.SERIES['kuramoto'][0],
          'zero': vs.SERIES['kuramoto_omega0'][0]}

centered = {}
for name in names:
    phases = saved[name].astype(np.float64)
    centered[name] = phases - phases.mean(axis=1, keepdims=True)
# Shared range: 1.05 x the largest per-frame 99.5th percentile of |phase - mean|
# over both models, so no frame of either panel loses more than 0.5% of its
# points beyond the axes.
limit = max(1.05 * float(np.quantile(np.abs(centered[n]), 0.995, axis=1).max())
            for n in names)
clipped = max(float((np.abs(centered[n]) > limit).mean(axis=1).max()) for n in names)
assert clipped <= 0.005, clipped

rng = np.random.default_rng(0)
rows = y + 0.6 * (rng.random(y.shape[0]) - 0.5)

plt = vs.setup()
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

fig, axes = plt.subplots(1, 2, figsize=(vs.FIG_WIDTH_IN, 3.9), sharey=True,
                         dpi=args.dpi)
fig.subplots_adjust(left=0.075, right=0.985, top=0.735, bottom=0.215,
                    wspace=0.08)
fig.text(0.012, 0.975,
         'Learned-frequency phases keep moving relative to their mean',
         ha='left', va='top', fontsize=vs.FONT_SIZE_SUPTITLE,
         fontweight='medium', color=vs.TEXT)
fig.text(0.012, 0.893,
         'Cora, seed 0 · two separately trained T = 16 models · '
         'one channel each, the most spread at t = 0',
         ha='left', va='top', fontsize=vs.FONT_SIZE_ANNOTATION,
         color=vs.TEXT_SECONDARY)

scatters = {}
for ax, name in zip(axes, names):
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.6, int(y.max()) + 0.6)
    ax.set_yticks(range(int(y.max()) + 1))
    ax.grid(False)
    ax.axvline(0.0, color=vs.AXIS, lw=0.8, zorder=1)
    ax.set_xlabel('phase minus mean phase')
    ax.set_title(f'{labels[name]} · {100 * metrics[name]["test"]:.1f}% test',
                 loc='left', fontsize=vs.FONT_SIZE_PANEL_TITLE,
                 fontweight='medium', color=colors[name], pad=6)
    scatters[name] = ax.scatter(centered[name][0], rows, color=colors[name],
                                s=6, alpha=0.55, linewidths=0, zorder=2)
axes[0].set_ylabel('class')

stamp = fig.text(0.012, 0.03, '', ha='left', va='bottom',
                 fontsize=vs.FONT_SIZE_LABEL, fontweight='medium', color=vs.TEXT)
fig.text(0.985, 0.03,
         'same horizontal scale in both panels; in every frame, at most 0.5% '
         'of points lie beyond the axes', ha='right', va='bottom',
         fontsize=vs.FONT_SIZE_ANNOTATION, color=vs.TEXT_SECONDARY)


def update(i):
    for name, scatter in scatters.items():
        scatter.set_offsets(np.column_stack([centered[name][i], rows]))
    stamp.set_text(f't = {grid[i]:.2f}')
    return list(scatters.values()) + [stamp]


out = osp.join(args.out, 'synchronization.gif')
anim = FuncAnimation(fig, update, frames=len(grid), blit=False)
anim.save(out, writer=PillowWriter(fps=max(2, round(len(grid) / 6))))
print('wrote', out, 'shared limit', round(limit, 3),
      'max clipped per frame', round(100 * clipped, 3), '%')
