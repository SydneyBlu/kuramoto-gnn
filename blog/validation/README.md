# Final blog validation

The tutorial, installation pin, and `results.json` use code revision `25e47d72c00a2ae650a08845df6cf91d7690fd43`. GitHub PR #10957 was verified at this head on 2026-12-09. `SOURCE_REVISION.json` records hashes of its two modules.

## Executed checks

All seven notebook code cells, including installation from GitHub, passed locally with Python 3.12.14, PyTorch 2.10.0+cpu, and torchdiffeq 0.2.5. The install cell explicitly replaces same-version PyG builds; the next cell asserts the installed VCS commit. `tutorial_executed.ipynb` and the public tutorial retain these outputs. This is not a hosted Colab execution claim.

`validate.py` was independently rerun against the installed revision; `results.json` and `tutorial_numerics_torch210.json` record the results. The small float64 CPU checks are not a replacement for the full test suite or historical classification benchmarks. Table 1 uses these current measurements. `results_0ce779764.json` preserves the previous revision's results; `HISTORICAL_CHECKS.md` preserves earlier validation notes.

Run `python validate.py` in the pinned environment to overwrite the adjacent results file. `compatibility_recipe.py` documents the released-code configuration, separate from benchmark reproduction.

The current blog snippets ran successfully (`tutorial_snippets.log`). The seeded 200-epoch CLI run reached its final restored-checkpoint evaluation: validation 0.8180, test 0.8150 (`tutorial_cli.log`). The corrected `propagate` call with `h=None` also passed a shape and finiteness check.

## Figure provenance

Figure 1 is a numerical toy simulation, not trained-model data. Run `python make_sync_regimes.py` with numpy and matplotlib; the adjacent `viz_style.py` supplies styling. The script records the graph, frequencies, initial states, seed, and integrator settings. Its regenerated PNG matched the blog asset byte for byte. The final phase spread in the equal-frequency case is about 0.00106 radians; the distinct-frequency case has velocity standard deviation about 0.000409 at T=15. These are approximate finite-time regimes, not a universal synchronization theorem.

Other figure and benchmark sources remain documented in HISTORICAL_CHECKS.md and the linked comparison-branch experiment report. No historical benchmark has been relabeled as a current-revision rerun.

## Publication checks

The Medium-ready HTML is a local export; no Medium draft has been created. The previous hosted Colab attempt returned “Failed to fetch” before execution, so no hosted execution is claimed. The notebook is an optional reader resource; Project 3 submits the PR as its code deliverable.

## Sparse usage example

The added CSR inference snippet was run after the exact 20-epoch blog tutorial in the pinned local CPU environment. It returned `[2708, 7]` logits and agreed with edge-list inference to a maximum absolute difference of `7.152557373046875e-07`; `torch.testing.assert_close` passed with rtol and atol of `1e-4`. See `tutorial_sparse.log`. This check uses explicit native CSR and does not claim a new SparseTensor benchmark or hosted notebook execution.

The complete seven-cell companion notebook was rerun after adding the native CSR comparison. Its saved output reports a maximum logit difference of `7.152557373046875e-07` from edge-list inference. The run reinstalled and asserted revision `25e47d72c00a2ae650a08845df6cf91d7690fd43`; all cells completed without errors. This was a local CPU run, not hosted Colab.
