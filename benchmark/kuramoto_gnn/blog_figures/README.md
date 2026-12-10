# Blog figure scripts

These scripts draw Figures 2–8 of the KuramotoGNN blog post (the `blog/`
folder on the `blog-rewrite` branch) from the results in this directory.
Run them from `benchmark/kuramoto_gnn`. Each writes to `--out`, or to
`$FIG_OUT` if `--out` is not given, or else to the current directory. They
need numpy, matplotlib and Pillow, but not torch.

| Blog figure | Script | Inputs (relative to `benchmark/kuramoto_gnn`) | Command |
|---|---|---|---|
| Figure 2, `three_node_example.png` | `make_three_node.py` | none (illustrative values) | `python blog_figures/make_three_node.py --out OUT` |
| Figure 3, `implementation_overview.png` | `make_implementation.py` | none (diagram) | `python blog_figures/make_implementation.py --out OUT` |
| Figures 4 and 5, `study_accuracy.png`, `study_cost.png` | `fig_study.py` | `results/sherlock_S/records/final_*.jsonl`, `results/sherlock_S/records/cost_final_*.jsonl`; helpers `study/blog_figures.py`, `study/report.py` | `python blog_figures/fig_study.py --out OUT` |
| Figure 6, `oversmoothing.png` | `fig_oversmoothing.py` | `results/sherlock_A/results/oversmoothing/{kuramoto,kuramoto_omega0,gcn}.json`, `results/sherlock_C/results/oversmoothing/diffusion.json`, `results/sherlock_J/results/oversmoothing_cora/baselines.json` | `python blog_figures/fig_oversmoothing.py --out OUT` |
| Figure 7, `velocity_dispersion.png` | `fig_velocity.py` | `results/sherlock_D/results/synchronization/metrics.json`, `results/sherlock_D/results/synchronization_grid025/metrics.json` | `python blog_figures/fig_velocity.py --out OUT` |
| Figure 8, `synchronization.gif` | `fig_phases_gif.py` | `results/sherlock_D/results/synchronization_grid025/{phases_grid025.npz,metrics.json}` | `python blog_figures/fig_phases_gif.py --out OUT` |

Two figures come from scripts elsewhere:
* Figure 1 (`sync_regimes.png`), a toy simulation, is drawn by
  `blog/validation/make_sync_regimes.py` on the blog branch.
* The Medium table images are drawn by `blog/medium/render_tables.py`, also
  on the blog branch.

`viz_style.py` holds the shared style; the blog's `blog/validation/viz_style.py`
is the same file. `fig_study.py`, `fig_oversmoothing.py` and `fig_velocity.py`
also write the plotted values as CSV files, and assert the values that the
blog quotes. `fig_study.py` additionally writes `study_cost_memory.png`, which
the blog does not use.

## Figure 8 data

`synchronization.py` saves its phase trajectories as `trajectories.pt`. The
repository does not track `*.pt` files, so `phases_grid025.npz` stores the
arrays that Figure 8 plots, converted from that file without any change to
the values by `pt_numpy.py`, which needs no torch:
* `learned` and `zero`: float32, 65 times × 2,708 nodes, one channel per model;
* `learned_channel` and `zero_channel`: the channel with the largest phase
  spread at t = 0 in each model;
* `y`: class labels;
* `time`: the time grid.

`results/sherlock_D/README.md` records the source file.

`synchronization.py --plot_only` draws the run-time plots, including
`phases.gif`, which has a separate scale per panel. The blog's GIF comes from
`fig_phases_gif.py`: both panels share one scale, and the frame states the
takeaway, how models and channels were chosen, and the clipping. Its dots are
jittered vertically within class rows by a seeded numpy generator, so their
heights differ from `phases.gif`; their positions along the phase axis are
the saved data.

## Reproducing the published images

Run from these scripts, the following environment reproduced the published
PNGs and the GIF byte for byte (`cmp`), and the GIF frame by frame:
* Python 3.14.4, matplotlib 3.11.2, numpy 2.5.3, Pillow 12.3.0;
* Lato 2.015 (Debian/Ubuntu package `fonts-lato` 2.015-1build1).

Without Lato, `viz_style.py` falls back to another sans-serif font, so the
text, and with it the images, differ slightly.
