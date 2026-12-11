# Final blog validation

The blog and the notebook install the code of PR #10957, the `kuramoto-gnn` branch of SydneyBlu/kuramoto-gnn. The checks below ran on code revision `bf0110fdfe31721c5acedeca5c426f4f75321419`, the head of that branch when they ran; `SOURCE_REVISION.json` records hashes of its two modules, `branch_head.log` shows that the public branch pointed at it when the checks ran, and `results.json` and the saved notebook outputs come from this revision.

## Executed checks

A Slurm job on a Stanford Sherlock CPU node (job Z4; Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5) ran these checks against an export of that revision:

* The six notebook code cells after the install cell ran in order in one Python process, not a Jupyter kernel, with the exported revision on `PYTHONPATH`. The install cell and the installed-revision check in the next cell were not run, so the install cell has no saved output. `tutorial_executed.ipynb` and the public tutorial retain the outputs of this run. This is not a hosted Colab execution claim.
* `validate.py` ran against the same export and wrote `results.json`, which the post’s “How do we know the implementation is correct?” summarizes; the notebook's last code cell repeated the same checks with identical values (`tutorial_numerics_torch210.json`). The small float64 CPU checks are not a replacement for the full test suite or historical classification benchmarks. `results_0ce779764.json` preserves an earlier revision's results; `HISTORICAL_CHECKS.md` preserves earlier validation notes.
* The blog's code snippets ran (`tutorial_snippets.log`). The blog's 200-epoch CLI command, which sets no seed, reached its restored-checkpoint evaluation: validation 0.8140, test 0.8230 (`tutorial_cli.log`).

Run `python validate.py` in an environment with the PR installed to overwrite the adjacent results file. `compatibility_recipe.py` documents the released-code configuration, separate from benchmark reproduction.

Earlier, on revision `25e47d72c`, the full seven-cell notebook, including installation from GitHub, also passed locally with Python 3.12.14, PyTorch 2.10.0+cpu, and torchdiffeq 0.2.5. `bf0110fdf` differs from it in half-precision attention, the casting of edge weights before duplicate edges are merged, gradients on empty graphs, argument checks (including keyword-only `omega` and `return_attention_weights`), the repr, a copy of `solver_kwargs`, docstrings and help texts, tests, the CI workflow, the classifier example's `--adjoint` and `--checkpoint` options, and the oscillator example; the float32 and float64 CPU results used here are unchanged.

## Figure provenance

Figure 1 is a numerical toy simulation, not trained-model data. Run `python make_sync_regimes.py` with numpy and matplotlib; the adjacent `viz_style.py` supplies styling. The script records the graph, frequencies, initial states, seed, and integrator settings. Its regenerated PNG matched the blog asset byte for byte. The final phase spread in the equal-frequency case is about 0.00106 radians; the distinct-frequency case has velocity standard deviation about 0.000409 at T=15. These are approximate finite-time regimes, not a universal synchronization theorem. The blog now shows this toy system as an animation, `../sync_comparison.gif`: run `python make_sync_animation.py` (numpy, matplotlib and Pillow). It reuses the graph, seed, initial phases, coupling and integrator of `make_sync_regimes.py`, sets the natural frequencies to zero in the left panel and keeps the distinct frequencies in the right panel, and plots phases relative to the network average up to T=10 (phase spread 3.729 rad at the start; 0.0112 rad without frequencies and 1.662 rad with them at T=10). The static `../sync_regimes.png` is no longer referenced by the blog.

Figures 2–4 and 6–8 (`three_node_example.png`, `implementation_overview.png`, `study_accuracy.png`, `oversmoothing.png`, `velocity_dispersion.png` and `synchronization.gif`) are drawn by the scripts in [`benchmark/kuramoto_gnn/blog_figures/`](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/blog_figures) on the comparison branch, from the benchmark results stored there. Its README lists each figure's script, inputs and command, and the environment that reproduced the published images byte for byte; it numbers the figures as an earlier version of the post did, in which Figure 5 was `study_cost.png`.

Figure 5, `../embedding.png`, is the t-SNE figure of job H (`python embedding.py --out results/embedding` on the comparison branch, `KuramotoGNN` code `ab160ff54`), byte for byte the file `results/sherlock_H/results/embedding/embedding.png` stored there. Figure 9, `../coupling_recovery.png`, plots the stored estimates of the held-out prediction study of job Q (`KuramotoConv` code `e0cd40a4e`) without rerunning it: run `python make_coupling_recovery.py` with numpy and matplotlib as its docstring describes; it prints the numbers quoted in the post (mean relative error of K at σ = 0.2: 1.39% for the gradient fit and 16.26% for the regression). The reproduction numbers in “Reproducing the paper” come from job J (`8b3c02a33`), in the experiment report's section “The paper's Cora setting”. Benchmark sources remain documented in HISTORICAL_CHECKS.md and the linked comparison-branch experiment report. No historical benchmark has been relabeled as a current-revision rerun.

## Publication checks

The Medium-ready HTML is a local export; no Medium draft has been created. The previous hosted Colab attempt returned “Failed to fetch” before execution, so no hosted execution is claimed. The notebook is an optional reader resource; Project 3 submits the PR as its code deliverable.

## Sparse usage example

The notebook's native CSR cell reuses the 20-epoch Cora model in evaluation mode. In the job Z4 run, its logits differed from edge-list inference by at most `7.152557373046875e-07`. This check uses explicit native CSR and does not claim a new SparseTensor benchmark or hosted notebook execution. `tutorial_sparse.log` keeps the same comparison from the earlier local run on `25e47d72c` (maximum difference `7.152557373046875e-07`).
