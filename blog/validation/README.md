# Blog validation

The blog and the companion notebook install the code of PR #10957, the `kuramoto-gnn` branch of SydneyBlu/kuramoto-gnn. This directory keeps the checks behind the post's statements about that code and the sources of its figures.

## Checks of the code

The files here come from a run on code revision `bf0110fdfe31721c5acedeca5c426f4f75321419`, the head of the PR branch at the time (CPU; Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5). `SOURCE_REVISION.json` records hashes of the two new modules, and `branch_head.log` shows that the branch pointed at this revision.

* **Numerical checks.** `validate.py` compares the dense reference, sparse and edge-list outputs, and direct and adjoint gradients, in a small float64 example, and measures how the RK4 error shrinks as the step is halved. Its output, `results.json`, backs the post's summary of these checks at the end of “Implementing KuramotoGNN in PyG”. To rerun it, install the PR and run `python validate.py`, which overwrites `results.json`. These are small checks, not a replacement for the PR's test suite.
* **Code blocks and notebook.** The post's code blocks (`tutorial_snippets.log`) and the notebook's code cells after the install cell (`tutorial_executed.ipynb`, `tutorial_numerics_torch210.json`) ran in one Python process; the 20-epoch tutorial reached 81.6% test accuracy. `tutorial_sparse.log` keeps the edge-list vs. native CSR comparison (largest difference 7.2 × 10⁻⁷), and `tutorial_cli.log` the output of the post's example command, run without `--seed`. The install cell was not run, and the notebook has not been run on hosted Colab.
* **Final PR revision.** The same code blocks and notebook also passed against `d45b4dde6`, which changes documentation, tests and the examples' options relative to `bf0110fdf` (the PR head `9f6245199` corrects only one docstring sentence); that run is recorded with the PR's validation results in the [experiment report](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md). Since then, the post has changed only in prose, figures and code comments, and it dropped one code block (the prescribed-weight simulation) and its links to the notebook.

## Figure provenance

* **Figure 1** (`../sync_comparison.gif`) is a toy simulation, not trained-model data: `python make_sync_animation.py` (numpy, matplotlib and Pillow) draws it with the graph, seed, initial phases, coupling and integrator of `make_sync_regimes.py`. Without natural frequencies, the phase spread falls from 3.729 to 0.0112 rad by T = 10; with them, it is 1.662 rad. (`make_sync_regimes.py` also draws the static `../sync_regimes.png`, which the post no longer uses.)
* **Figures 2–4 and 6–8** (`three_node_example.png`, `implementation_overview.png`, `study_accuracy.png`, `oversmoothing.png`, `velocity_dispersion.png` and `synchronization.gif`) are drawn by the scripts in [`benchmark/kuramoto_gnn/blog_figures/`](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/blog_figures) on the comparison branch, from the benchmark results stored there. Its README lists each figure's script, inputs and command; it numbers the figures as an earlier version of the post did, in which Figure 5 was `study_cost.png`.
* **Figure 5** (`../embedding.png`) is the t-SNE figure of the experiment report's section “Embeddings of shallow and deep models” (`KuramotoGNN` code `ab160ff54`), byte for byte the file stored with those results.
* `../coupling_recovery.png`, no longer in the post, plots the stored estimates of the report's “Held-out trajectory prediction” study (`KuramotoConv` code `e0cd40a4e`) without rerunning it: `python make_coupling_recovery.py`, with numpy and matplotlib, as its docstring describes (mean relative error of K at σ = 0.2: 1.39% for the gradient fit, 16.26% for the regression).

The numbers in “Comparing with the original implementation” come from the report's section “The paper's Cora setting” (code `8b3c02a33`). Results from earlier code revisions are labeled as such in the post; none was rerun on the final revision.

## Other files

* `HISTORICAL_CHECKS.md`, `results_0ce779764.json` and `results_candidate_49c870e30.json`: checks of earlier revisions.
* `figures.py` and the `*.json` data files beside it: early figure drafts and the input-drive control numbers (see `HISTORICAL_CHECKS.md`).
* `compatibility_recipe.py`: builds the released code's Cora configuration from the PR's options; the post does not use it.
* `../medium/`: the Medium version of the post, generated from `../index.html` (see its README).
