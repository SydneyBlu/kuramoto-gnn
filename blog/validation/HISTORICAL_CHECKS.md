# Historical checks before the final revision

The following notes describe earlier checks; see README.md for the current revision. File names below refer to the files as they were then: the 0ce779764 results are now in `results_0ce779764.json`, and `results.json`, `tutorial_cli.log`, `tutorial_executed.ipynb` and the tutorial logs now hold the run described in README.md.

# Blog checks and figure sources

## Numerical validation

`results.json` records a rerun on exact public PR head `0ce779764376a1ec74a87cab966a3f2d761677f9`, read from GitHub on 2026-12-09. This is the current public revision, not a declaration that the user has selected it as the final submission. The older candidate measurements remain in `results_candidate_49c870e30.json`.

The code was exported with `git archive` into an isolated directory. `SOURCE_REVISION.json` records the revision and SHA-256 hashes of both new modules. The script checks those hashes when that manifest is in the imported checkout root; otherwise it records the imported checkout's Git revision.

With the target code on PYTHONPATH and the environment recorded in `results.json`:

```bash
PYTHONPATH=/path/to/target-checkout python /path/to/blog/validation/validate.py
```

This overwrites adjacent `results.json`. The checks are a small CPU/float64 example, not the full test suite or a classification rerun. The RK4 reference is numerical, not exact. Rerun on the final submission if its revision differs.

## Figures and forcing table

`figures.py` computes the T=8 forcing table directly from raw runs. It also draws early drafts of the three-node illustration and the velocity-dispersion plot; the blog's figures come from `benchmark/kuramoto_gnn/blog_figures/` on the comparison branch (see README.md, "Figure provenance"). It requires matplotlib:

```bash
python figures.py --results-root /path/to/comparison-checkout/benchmark/kuramoto_gnn/results
```

The script writes beside itself; its PNGs are drafts, so do not copy them into `blog/`. Source data are also retained here:

- `velocity_step1.json`: `results/sherlock_D/results/synchronization/metrics.json`.
- `velocity_step025.json`: `results/sherlock_D/results/synchronization_grid025/metrics.json`.
- `{dataset}_{model}.json`: `results/sherlock_R/results/controls/` for Cora, CiteSeer, and PubMed, models `kuramoto` and `diffusion_source`.
- `forcing_summary.json`: T=8, means and sample standard deviations over three seeds; difference is diffusion minus KuramotoGNN in percentage points.

These measurements were read from comparison-branch checkout `ee6e583c7`. Numerical velocity curves describe seed 0, all hidden channels, finite-difference velocities, and separate normalization to each curve's first interval. They provide no multi-seed uncertainty estimate. The three-node drawing is illustrative, not measured data.

## Clean-environment tutorial check (2026-12-09)

The blog's runnable Python examples and all six code cells of `kuramoto_tutorial.ipynb` were executed locally in a new Python 3.12 virtual environment with PyTorch 2.10.0+cpu, scipy 1.18.1, torchdiffeq 0.2.5, and PyG installed from GitHub revision `0ce779764376a1ec74a87cab966a3f2d761677f9`. The notebook installation cell ran too. This is local Jupyter execution, not a claim of execution on Google's hosted Colab runtime.

`tutorial_executed.ipynb` retains cell outputs; `tutorial_snippets.log` records the blog examples; `tutorial_numerics_torch210.json` records the notebook's numerical checks. The seeded 20-epoch Cora example reached 0.816 test accuracy; halving the integration step changed logits by at most 3.19e-5. These are smoke checks, not new benchmark results. Table 1 continues to report the explicitly labeled PyTorch 2.14.1 measurements in `results.json`.

## Medium export

Run `blog/medium/render_tables.py blog/index.html blog/medium` with matplotlib and beautifulsoup4, then run `to_medium.py` with the public image base `https://raw.githubusercontent.com/SydneyBlu/kuramoto-gnn/blog-rewrite/blog`. Medium uses four rendered table images with text alternatives, alongside the original HTML tables in the source draft.

The exact command `python examples/contrib/kuramoto_gnn.py --dataset Cora` also completed all 200 epochs with exit status 0 in the clean environment. `tutorial_cli.log` retains its output. This command is unseeded; its logged test score tracks the best-validation epoch and does not establish that the final weights were restored.

## Competitive-review revision

The public tutorial now retains the previously executed local notebook outputs and explicitly identifies their runtime. The early API example and revised simulation output/assertions were also executed successfully with the training and convergence snippets; `tutorial_snippets.log` records the rerun. No hosted Colab execution is claimed.

The paired Cora interval (Kuramoto-8 minus GCN-2: 1.78 points, 95% interval 1.11–2.45) comes from `results/sherlock_S/report/comparisons.csv` on the comparison branch. Relative spread and Fisher ratios come from the adjacent `summary.csv`; these are historical study results at layer revision `8145167d1`, not a rerun on the tutorial pin.

## Final precision checks

`compatibility_recipe.py` constructs the released-code Cora configuration and passed its small directed-graph forward/backward smoke test on the pinned revision with PyTorch 2.10 CPU. This is not another official-code equivalence or accuracy experiment. The Actor comparison in the article uses `actor,kuramoto-8,k0-8` from the same saved comparisons CSV: −2.388158 points, 95% interval [−3.006579, −1.671053].

The exact hosted Colab link was attempted in the in-app browser on 2026-12-09; Colab displayed a notebook-loading error, “Failed to fetch,” before execution. The cause was not established. Local notebook success remains the only execution evidence. No Medium-site rendering check was performed because the Medium draft has not yet been created.
