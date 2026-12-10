# Submission Manifest

This manifest reconciles the submitted PyG `KuramotoConv`/`KuramotoGNN` implementation (`pyg-team/pytorch_geometric#10957`, a draft), the benchmark/evidence branch (`kuramoto-gnn-comparison`), and the blog post (`blog-rewrite`). The submitted code is `892293071`: the head of `#10957` (branch `kuramoto-gnn` of `SydneyBlu/kuramoto-gnn`) and the commit that job Z5 validated. The benchmark runs used layer commits `ab160ff54`, `8b3c02a33`, `e0cd40a4e` and `8145167d1`. The layer changes since then leave their numbers unchanged on the paths they used, except that three commits can change some of them by floating-point rounding (`f2f65d0f9`, `b581d4d16` and `01cc84794`; see the applicability table below and "Remaining limitations").

## Artifacts and checks

| Artifact | Branch & commit | Where | What it contains | Checks that apply |
| --- | --- | --- | --- | --- |
| Implementation (submitted) | `kuramoto-gnn` at `892293071` (`r10`): `44530c8e7` plus the review rounds r3–r10 (`44530c8e7..892293071`; see the applicability table) | `pyg-team/pytorch_geometric#10957` (draft); fork & public `kuramoto-gnn` (the public branch is its head branch) | [KuramotoConv](https://github.com/SydneyBlu/kuramoto-gnn/blob/8922930719b861097649ec534ab2bbc3fed58532/torch_geometric/contrib/nn/conv/kuramoto_conv.py), [KuramotoGNN](https://github.com/SydneyBlu/kuramoto-gnn/blob/8922930719b861097649ec534ab2bbc3fed58532/torch_geometric/contrib/nn/models/kuramoto_gnn.py), [example](https://github.com/SydneyBlu/kuramoto-gnn/blob/8922930719b861097649ec534ab2bbc3fed58532/examples/contrib/kuramoto_gnn.py), [oscillator example](https://github.com/SydneyBlu/kuramoto-gnn/blob/8922930719b861097649ec534ab2bbc3fed58532/examples/contrib/kuramoto_oscillators.py), tests, docs, CI workflow `testing_kuramoto.yml`, [CHANGELOG](https://github.com/SydneyBlu/kuramoto-gnn/blob/8922930719b861097649ec534ab2bbc3fed58532/CHANGELOG.md) | Job Z5 ([`results/sherlock_Z5/`](results/sherlock_Z5/README.md)): validation `55437582`, GPU `55437581`; job Z4 validated r9 `bf0110fdf` and checked the blog ([`results/sherlock_Z4/`](results/sherlock_Z4/README.md), blog `55436304`); job Z3b validated r8 `328874e26` ([`results/sherlock_Z3b/`](results/sherlock_Z3b/README.md)) and job Z3 the intermediate `d6a2db7da` ([`results/sherlock_Z3/`](results/sherlock_Z3/README.md)); PyG's full test suite ran in job Z on `25e47d72c` ([`results/sherlock_Z/`](results/sherlock_Z/README.md), `55364376`) |
| Benchmark / evidence | `kuramoto-gnn-comparison` at the commit that contains this file | `fork` & `public` `kuramoto-gnn-comparison` | [README](README.md), [EXPERIMENTS](EXPERIMENTS.md), [PR_DESCRIPTION](PR_DESCRIPTION.md), scripts, [results/](results/), [blog_figures/](blog_figures/README.md) (the scripts of the blog's Figures 2–8) | Jobs A–H (`ab160ff54`; README on `114e95ed1`, bitwise identical), J–N (`8b3c02a33`), P/Q/R (`e0cd40a4e`), S/T (`8145167d1`); see [EXPERIMENTS.md](EXPERIMENTS.md#L13). These are the experiments; the validation runs (I, O, Q, Q2, …, W, Z, Z2, Z3, Z3b, Z4, Z5) are listed under [Validation of the submission](EXPERIMENTS.md#validation-of-the-submission) and below |
| Blog post | `59019f01e` (branch `final-blog-r8`), the head of `blog-rewrite` | `SydneyBlu/kuramoto-gnn` (`blog-rewrite`) | `blog/index.html`, figures, `blog/medium/index.html`, `blog/kuramoto_tutorial.ipynb`, `blog/validation/` | Job Z5 `55447475` ([`blog/`](results/sherlock_Z5/blog/)) checked `59019f01e` against `892293071`, the head of the public `kuramoto-gnn` branch: its 8 code blocks, the Medium version, the notebook, `validate.py` and the example command pass. `59019f01e` applies a revised draft of the post (prose, three fewer code blocks, re-rendered Medium tables); job Z4 `55436304` ([`blog/`](results/sherlock_Z4/blog/)) had checked the earlier text at `f743ee69a` against `bf0110fdf`, and `blog/validation/` keeps that check's records. The post installs the `kuramoto-gnn` branch instead of a pinned commit. Figures 2–8 are drawn by [`blog_figures/`](blog_figures/README.md) from this branch's results |

- **8145167d1** ([EXPERIMENTS.md](EXPERIMENTS.md#validation-of-the-submission)): job S `55243430` ([`results/sherlock_S/validate/`](results/sherlock_S/validate/): `pytest` `FULL_TEST=1` 60 passed, `mypy` `linting.yml` same 9 base errors/0 new & strict 0 issues, Sphinx `-W` no new warnings, `pre-commit` passed, example CPU & `--sparse`); job `55284731` ([`results/sherlock_S/validate3/`](results/sherlock_S/validate3/): `torch_sparse` `pytest` 60 passed, `sparse_conditioning_check` explains the 5 ill-conditioned `sparse_tensor_check` cases); job V `55288535`/`55289040` ([`results/sherlock_V/step1/`](results/sherlock_V/step1/), [`step2/`](results/sherlock_V/step2/): blog `6e394490c` code blocks via [`snippet_test.py`](snippet_test.py), blog example, fresh-clone install from public `kuramoto-gnn`).
- **44530c8e7** ([`results/sherlock_W/`](results/sherlock_W/README.md)): job W (`55311503`, [`validate/`](results/sherlock_W/validate/)) passed `pytest` `FULL_TEST=1` (63 passed, without and with `torch_sparse` 0.6.18), `mypy` per `linting.yml` (same 9 base errors, none new), strict `mypy` on both modules, Sphinx `-W` (no new warnings), `pre-commit` with real hooks, and the example with/without `--sparse` (reproducible with `--seed`). It exited 1 on the same two items as job S (offline `isort` flags upstream import order while `pre-commit` `isort` passed; `sparse_tensor_check` flags the same 5 ill-conditioned cases documented in [EXPERIMENTS.md](EXPERIMENTS.md#validation-of-the-submission)). `sparse_conditioning_check` crashed on a stale script copy; its rerun with this branch's scripts (`55315204`, [`sparse/`](results/sherlock_W/sparse/)) passed, again with 63 tests passing under `torch_sparse`. The blog's code blocks at `987415195` passed against `44530c8e7` (`55312220`, [`blog/`](results/sherlock_W/blog/)).
- **25e47d72c** ([`results/sherlock_Z/`](results/sherlock_Z/README.md)): job Z passed `pytest` `FULL_TEST=1` (205 passed and 12 skipped without `torch_sparse`, 217 passed with it; on the GPU 220 passed and 12 skipped, including the 9 reduced-precision and autocast cases on `cuda:0`), `mypy` per `linting.yml` (same 9 base errors, none new), strict `mypy`, Sphinx `-W` (no new warnings), `pre-commit`, both examples, the benchmark-import and duplicate-edge checks, and the blog checks of `d569a28fb`. PyG's whole test suite (`55364376`) has no regression over the 5,132 tests that ran on both the PR tree and its base before the time limit (see "Remaining limitations").
- **cc5a7d466** ([`results/sherlock_Z2/`](results/sherlock_Z2/README.md)): job Z2 reran job Z's checks except the full suite: 214 passed and 12 skipped without `torch_sparse`, 226 passed with it, 229 passed and 12 skipped on the GPU (the 9 new overflow tests account for the differences); `mypy`, strict `mypy`, Sphinx `-W`, `pre-commit` and the examples as in job Z; the blog at `a70c86b86` passed its snippet, notebook and `validate.py` checks.
- **d6a2db7da** ([`results/sherlock_Z3/`](results/sherlock_Z3/README.md)): job Z3 (validation `55398825`, GPU `55398823`) reran job Z2's checks, without the blog check, on this intermediate state of r8: 216 passed and 12 skipped without `torch_sparse` and 228 passed with it (job Z2: 214 and 226; two new tests), and 239 passed and 12 skipped on the GPU, with 23 cases on `cuda:0` (the attention-overflow tests now also run there); every step's exit code as in job Z2.
- **328874e26** ([`results/sherlock_Z3b/`](results/sherlock_Z3b/README.md)): job Z3b (validation `55422144`, GPU `55422142`) reran job Z3's checks on r8, with the same test counts and exit codes; branch coverage 99% of `kuramoto_conv.py` and 100% of `kuramoto_gnn.py`. Its blog check (`55424341`) ran job Z2's checks on the blog at `4f2d7b797`: the 11 code blocks, the notebook and `validate.py` pass with the same numbers as in job Z2, the post's (unseeded) example command runs, and the public `kuramoto-gnn` branch pointed to `328874e26` when it ran.
- **bf0110fdf** ([`results/sherlock_Z4/`](results/sherlock_Z4/README.md)): job Z4 (validation `55433439`, GPU `55433438`) reran job Z3b's checks on r9, with the same test counts, exit codes and coverage, plus the example's new options: with `--adjoint` its first epoch logs the training loss of the seeded run without it, and a `--checkpoint` file reloads as the example's docstring shows and reproduces the logged accuracies ([`reload_check.py`](reload_check.py)). Its blog check (`55436304`) ran on the blog at `f743ee69a`, whose editorial revision changed five code blocks: the 11 code blocks, the notebook and `validate.py` pass with the same numbers as in job Z3b, and the public `kuramoto-gnn` branch pointed to `bf0110fdf` when it ran.
- **892293071** ([`results/sherlock_Z5/`](results/sherlock_Z5/README.md)): job Z5 (validation `55437582`, GPU `55437581`) reran job Z4's validation and GPU checks on the final code, with the same test counts, exit codes and coverage. The updated [`reload_check.py`](reload_check.py) loads the checkpoint as the r10 docstring does (`map_location='cpu'`, then `model.eval()`) and reproduces the logged accuracies; a checkpoint saved on the GPU loads and gives its logged accuracies on the CPU with the GPU hidden. The PR body's three Python blocks pass on the PR tree and after its install command in a fresh virtual environment ([`pr_body_snippets.py`](pr_body_snippets.py)); that install ran before the push and resolved the branch to `bf0110fdf`, which differs only in docstrings. The blog post is unchanged, so job Z5 did not rerun the blog check.

In jobs Z to Z5 the only failing steps were the known ones: the offline `isort` false positive, the 5 ill-conditioned `sparse_tensor_check` comparisons, and `mypy` and Sphinx exiting 1 on the PR tree and its base alike, with no new errors or warnings.

## Do earlier experiments apply up to `892293071`?

Layer commits in `ab160ff54..892293071` (`torch_geometric/contrib`; commits that change only tests, CI or the example are listed after the table):

| Commit | One-line summary | Can it change the numbers of experiments run on earlier commits? |
| --- | --- | --- |
| `8b3c02a33` | Add strict `mypy` annotations, `isinstance(..., SparseTensor)`, signature/docstring edits | **no**: types, equivalent `isinstance` checks, formatting, and docstrings only |
| `e0cd40a4e` | Note quadratic `torch.sparse` backward memory in `KuramotoConv` docstring | **no**: docstring-only in `torch_geometric/contrib` |
| `4fe7a74ed` | Validate `aggr`, `decomposed_layers`, positive `in_channels`/`heads`/`attention_channels` | **no**: validation errors for invalid inputs, tests, and docstrings only |
| `b581d4d16` | Rewrite `squareplus` (`2/(hypot-x)`, `clamp_min(tiny)`), `vector_norm` mean-field `r`, reset `act` | **float32 rounding on a path the official-option runs used**: `normalization="squareplus"` now uses the equal form `2 / (hypot(x, 2) - x)` and a clamped group sum, which differ materially only for scores about 1e4 or more below the group maximum or for tiny group sums. `mean_field=True` now computes `r` with `torch.linalg.vector_norm` instead of `sqrt(max(sin² + cos², 1e-12))`: equal wherever `r >= 1e-6`, but not guaranteed to round identically. Both options are used only by the official-option configurations of [`compare_official.py`](compare_official.py), [`ablation.py`](ablation.py) (`OFFICIAL`) and [`other_datasets.py`](other_datasets.py) (`kuramoto_official`), which all ran on `ab160ff54`, `8b3c02a33` or `e0cd40a4e` and were not re-run. Since this commit, the rewritten formulas are checked only by unit tests, including against a dense reference of the equation (`test_kuramoto_conv_dense_reference` over mean-field × normalization × direction × solver, and the `squareplus` tests), which passed in jobs Q2, S and W. The `act` reset affects only learnable activations (every run used ReLU). |
| `08ad2b28d` | Include query and key biases in `KuramotoConv` docstring attention formula | **no**: docstring-only |
| `8145167d1` | Add `batch` for `squareplus`; disallow `edge_weight` with `attention=True`; cast weights to `x.dtype`; check finite `time`/`step_size` and `node_dim=0` | **only for a non-default path**: `normalization="squareplus"` with `batch`, `edge_weight` with `attention=True` (neither passed in any benchmark), or mixed-dtype `edge_weight`/sparse values with `attention=False` (sysid/held-out used `float64`) |
| `44530c8e7` | Validate `x`, `omega`, and `edge_weight` shapes in `KuramotoConv.forward`; add `--seed` to example | **no**: validation errors for invalid input shapes and docstrings only |
| `7da4142e4` | Document the solver settings and a step-size convergence check | **no**: docstrings only |
| `f2f65d0f9` | Merge duplicate edges for every input format; validate `coupling` and solver options | **float rounding at most**: no graph the experiments used has duplicate edges (job Z pretest `55322930`, which loaded every dataset through the scripts' own loaders, KarateClub included; the synthetic graphs cannot have them), so the merge itself changes nothing. But `coalesce` now sorts edge lists that are not sorted by source node, which changes only the order of the sums over each node's edges. That applies to the flipped edge lists of [`compare_official.py`](compare_official.py) and [`ablation.py`](ablation.py) (all their configurations), the official options on directed graphs in [`other_datasets.py`](other_datasets.py), and the edge order of `canonical_undirected_edges` in [`system_identification.py`](system_identification.py) and [`trajectory_prediction.py`](trajectory_prediction.py) (float64). Edge lists that are already sorted by source, such as those of PyG's coalesced datasets and of `to_undirected`, and sparse inputs are not reordered. The GPU runs were not bitwise reproducible before this commit either (see [EXPERIMENTS.md](EXPERIMENTS.md)). The solver-option checks raise errors only for options that no script passes |
| `4a736670e` | Convert `EdgeIndex` inputs to plain edge lists before coalescing | **no**: fixes `EdgeIndex` inputs after `f2f65d0f9`; no script passes one |
| `d8608b594` | Document that PyTorch cannot backpropagate to duplicate CSR values | **no**: docstring and test only |
| `2062a5f15` | Validate edge-index, `batch` and `omega` dtypes; cast `omega` to the dtype of `x` | **no**: every script that passes `omega` uses the dtype of `x` (float64 in system identification) |
| `543651906` | Return early for graphs without nodes | **only for a non-default path**: graphs without nodes, which no experiment used |
| `3d60a02c6` | Validate `method` at construction | **no**: errors for unknown methods only |
| `744e030fe` | Private helpers, fuller `repr`, `aggr` and `flow` checks | **no**: defaults unchanged; `FIXED_GRID_METHODS`, which `other_datasets.py` imports, is public again in `097378fe3` |
| `0bc1fac9b` | Validate `KuramotoGNN` arguments; optional `omega` argument | **no**: validation errors, and `omega=None` (the default) keeps `Ω = X(0)` |
| `0954d3b2f`, `60a88c0f9` | Docstring corrections (`60a88c0f9` also changes the example) | **no**: docstrings only in `torch_geometric/contrib` |
| `88306c918`, `dd3ab68bb` | Add `return_attention_weights` and its typing overloads | **no**: the default `None` returns the same output as before, and no script requests the weights |
| `097378fe3`, `b2ed13202`, `fbd0254b2`, `38dd5aead` | Restore the public `FIXED_GRID_METHODS`; `yapf`/`ruff` formatting and typing | **no**: names, formatting and type comments only |
| `49c870e30` | Reject non-empty edges for graphs without nodes; restrict edge-index dtypes | **no**: errors for invalid inputs only |
| `01cc84794` | Evaluate `squareplus` as PyG's `softmax` of `asinh(x / 2)`, computed in float32 for float16/bfloat16 | **float32 rounding on a path the official-option runs used**, as for `b581d4d16`: ordinary float32 and float64 scores agree with the previous formula to 1 ulp, per the commit message. The same configurations as there are affected; they were not re-run |
| `54b55463c` | Check edge-index bounds, cast integer indices to `long`, reject `explain=True` | **no**: all datasets use `int64` indices within bounds |
| `847e304c5` | Make `omega` keyword-only in `KuramotoGNN.forward` | **no**: no script passes `omega` to `KuramotoGNN` |
| `815e38849` | Reuse the sparse structures in `_attention_weights` | **no**: `_attention_weights` runs only for `return_attention_weights=True` |
| `5f1b57fe5` | Compute attention scores of float16/bfloat16 inputs in float32 | **only for a non-default path**: float16/bfloat16 inputs, which no experiment used; float32 and float64 run the same operations as before |
| `ef74f1897`, `a089bce0c` | Qualify the step-size convergence check; document the reduced-precision test scope | **no**: docstrings only |
| `07a0fd44a` | Cast edge weights to the dtype of `x` before merging duplicates; zero (not missing) gradients on graphs without nodes or edges | **only for a non-default path**: edge weights of a dtype other than that of `x` together with duplicate edges (the scripts that pass weights use float64 for both, and no graph has duplicates), or graphs without nodes or edges, which no experiment used |
| `1fddee816` | Keep attention coefficients in float32 under `torch.autocast` on any device | **only for a non-default path**: `torch.autocast`, which no script uses |
| `84bcc9589` | Make `omega` and `return_attention_weights` keyword-only in `KuramotoConv.forward` | **no**: every script and the blog pass `omega` by keyword, and none passes `return_attention_weights` |
| `7fc5f92a3` | Show only applicable options in `repr`; module constants as `frozenset`; docstrings | **no**: `repr`, docstrings, and immutable constants (`other_datasets.py` only tests membership in `FIXED_GRID_METHODS`) |
| `d6a2db7da` | Check `decomposed_layers` and negative `batch` entries in `forward`; qualify the reduced-precision docs | **no**: errors for invalid settings only (`decomposed_layers=1`, and no experiment passes `batch`) |
| `13893ca31` | Correct the `solver_kwargs`, self-loop and mean-field docstrings | **no**: docstrings only |
| `4d855b111` | Cast sparse COO values to the dtype of `x` before coalescing; check `batch` only where it is used | **only for a non-default path**: COO values of a dtype other than that of `x` together with duplicate entries; the `batch` check only raises errors |
| `3b912f91c` | Give attention coefficients the dtype of `x` after autocast attention | **only for a non-default path**: `torch.autocast`; without it the coefficients already have the dtype of `x`, and the cast leaves float32 and float64 results unchanged |
| `328874e26` | Copy `solver_kwargs`; document where `KuramotoGNN` rejects an invalid `x` | **no**: a defensive copy and docstrings only |
| `3ef3b1091` | Reorder and condense the `KuramotoConv`/`KuramotoGNN` docstrings; state that existing self-loops are kept | **no**: docstrings only (with docstrings removed, the abstract syntax trees of both modules equal those of `328874e26`) |
| `bf0110fdf` | Restore facts and qualifiers lost in the docstring reorder | **no**: docstrings only |
| `892293071` | Qualify the agreement of batched and separately integrated graphs for adaptive solvers (docstring of `KuramotoConv`) | **no**: docstrings only (with docstrings removed, the abstract syntax tree equals that of `bf0110fdf`) |

Commits outside `torch_geometric/contrib`: `c1158cab9` (the example restores the weights of its best validation epoch), `54c352df8` (the example's explicit `--sparse-backend`) and `60a88c0f9` (`torch_geometric.device` in the example) change the example's own output, which the blog reports and job Z re-checks; `fc6d6adb4` changes only the final print of `examples/contrib/kuramoto_oscillators.py`; `00be38b5a` adds the CI workflow and `cc5a7d466` narrows its triggers and smoke-runs the examples; `ab1b6ae28` and `25e47d72c` change tests only. In r8, `211a4b630` adds help texts and argument checks to `examples/contrib/kuramoto_oscillators.py` and lists both examples in the CHANGELOG, `4d855b111` makes that example also reject non-finite arguments, and `d6a2db7da` rewords the `--sparse` help text of `examples/contrib/kuramoto_gnn.py`; with their defaults, both examples give the outputs of job Z2 (job Z3b). In r9, `df0682549` (merged in `305039871`) adds the example's `--adjoint` option, stores the constructor arguments in its checkpoints, makes the oscillator example report the loss of the recovered coupling after training, and extends the CI workflow's triggers and smoke runs; with their defaults, both examples give the outputs of job Z3b, apart from the oscillator example's reported loss (job Z4). In r10, `892293071` changes only the reload snippet in the docstring of `examples/contrib/kuramoto_gnn.py` (`map_location='cpu'` and `model.eval()`); both examples give the outputs of job Z4 (job Z5).

## Tested environments

Values come from each run's own `versions.log`. The torch_sparse and torch_scatter versions come from that run's `sparse_install.log`. Logs: [`results/sherlock_Z/`](results/sherlock_Z/README.md), [`results/sherlock_Z2/`](results/sherlock_Z2/README.md), [`results/sherlock_Z3/`](results/sherlock_Z3/README.md), [`results/sherlock_Z3b/`](results/sherlock_Z3b/README.md), [`results/sherlock_Z4/`](results/sherlock_Z4/README.md) and [`results/sherlock_Z5/`](results/sherlock_Z5/README.md). All runs were on Sherlock (Stanford) with the `py-pytorch/2.10.0_py314` module stack.

- **Job Z on `25e47d72c`** (blog `d569a28fb`):
  - validation, job `55364086` (`normal`, CPU, 4 threads): Python 3.14.2, PyTorch 2.10.0, NumPy 2.3.5, SciPy 1.16.3, GCC 12.4.0, mypy 2.4.1, sphinx-build 9.2.0. torchdiffeq was installed (no torchdiffeq skips in `pytest.log`); its version is not in this run's `versions.log`. The SparseTensor steps used torch_sparse 0.6.18 and torch_scatter 2.1.2, built from `pytorch_sparse` `ef897d8a0` and `pytorch_scatter` `f514c10f9`.
  - GPU, job `55364377` (`dev`): NVIDIA A30 MIG 1g.6gb, Python 3.14.2, PyTorch 2.10.0 with CUDA, torchdiffeq 0.2.5. The GPU `pytest` ran without torch_sparse; a second `pytest` ran with torch_sparse 0.6.18 (CPU build, GPU hidden).
  - blog check, job `55364378` (`normal`, CPU): Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5, SciPy 1.16.3.
- **Job Z2 on `cc5a7d466`**:
  - GPU, job `55393562` (`dev`): NVIDIA A30 MIG 1g.6gb, Python 3.14.2, PyTorch 2.10.0 with CUDA, torchdiffeq 0.2.5. The second `pytest` ran with torch_sparse 0.6.18 (CPU build, GPU hidden).
  - blog check of blog `a70c86b86`, job `55396047` (`normal`, CPU, 4 threads): Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5, SciPy 1.16.3. The blog installs the PR branch (`-b kuramoto-gnn`), which was at `cc5a7d466` when the job ran ([`blog/`](results/sherlock_Z2/blog/)).
  - the same check of blog `7a0a057ba`, which pins `cc5a7d466`, job `55394523` (`normal`, CPU): the same versions ([`blog_pinned/`](results/sherlock_Z2/blog_pinned/)).
  - validation, job `55393561` (`normal`, CPU, 4 threads): the same versions as job Z's validation: Python 3.14.2, PyTorch 2.10.0, NumPy 2.3.5, SciPy 1.16.3, GCC 12.4.0, mypy 2.4.1, sphinx-build 9.2.0. torchdiffeq was installed (no torchdiffeq skips in `pytest.log`); its version is not in this run's `versions.log`. The SparseTensor steps used torch_sparse 0.6.18 and torch_scatter 2.1.2, built from the same `pytorch_sparse` and `pytorch_scatter` commits ([`validate/`](results/sherlock_Z2/validate/)).
- **Job Z3 on `d6a2db7da` and job Z3b on `328874e26`** (blog `4f2d7b797`): the same versions as job Z2.
  - validation, jobs `55398825` and `55422144` (`normal`, CPU, 4 threads): Python 3.14.2, PyTorch 2.10.0, NumPy 2.3.5, SciPy 1.16.3, GCC 12.4.0, mypy 2.4.1, sphinx-build 9.2.0; torchdiffeq installed, its version not in `versions.log`. torch_sparse 0.6.18 and torch_scatter 2.1.2, built from the same `pytorch_sparse` and `pytorch_scatter` commits ([`validate/`](results/sherlock_Z3b/validate/)).
  - GPU, jobs `55398823` and `55422142` (`dev`): NVIDIA A30 MIG 1g.6gb, Python 3.14.2, PyTorch 2.10.0 with CUDA, torchdiffeq 0.2.5. The second `pytest` ran with torch_sparse 0.6.18 (CPU build, GPU hidden).
  - blog check of blog `4f2d7b797`, job `55424341` (`dev`, CPU, 4 threads): Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5, SciPy 1.16.3. The blog installs the PR branch (`-b kuramoto-gnn`), which was at `328874e26` when the job ran ([`blog/`](results/sherlock_Z3b/blog/)).
- **Job Z4 on `bf0110fdf`** (blog `f743ee69a`): the same versions as jobs Z3 and Z3b.
  - validation, job `55433439` (`normal`, CPU, 4 threads) and GPU, job `55433438` (`dev`, NVIDIA A30 MIG 1g.6gb): as for job Z3b, with torch_sparse 0.6.18 and torch_scatter 2.1.2 rebuilt from the same commits ([`validate/`](results/sherlock_Z4/validate/), [`gpu/`](results/sherlock_Z4/gpu/)).
  - blog check of blog `f743ee69a`, job `55436304` (`dev`, CPU, 4 threads): Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5, SciPy 1.16.3. The blog installs the PR branch (`-b kuramoto-gnn`), which was at `bf0110fdf` when the job ran ([`blog/`](results/sherlock_Z4/blog/)).
- **Job Z5 on `892293071`**: the same versions as job Z4.
  - validation, job `55437582` (`normal`, CPU, 4 threads) and GPU, job `55437581` (`dev`, NVIDIA A30 MIG 1g.6gb): as for job Z4, with torch_sparse 0.6.18 and torch_scatter 2.1.2 rebuilt from the same commits ([`validate/`](results/sherlock_Z5/validate/), [`gpu/`](results/sherlock_Z5/gpu/)). The PR body's install command ran in a fresh virtual environment of the same Python ([`pr_install.log`](results/sherlock_Z5/validate/pr_install.log)).
- **Not tested:** other Python or PyTorch versions, macOS, Windows, and other GPUs.

## Remaining limitations

### Of the code

- **Sparse inputs on large graphs.** With attention, PyTorch backpropagates to the values of a `torch.sparse` matrix through a dense N × N gradient (as of PyTorch 2.10; about 107 GiB on ogbn-arxiv). `edge_index` or `torch_sparse.SparseTensor` input avoids it.
  Sources: the `KuramotoConv` docstring; [PR_DESCRIPTION.md](PR_DESCRIPTION.md), "Results and limitations" › "Native sparse memory"; [EXPERIMENTS.md](EXPERIMENTS.md), "ogbn-arxiv".

- **Reduced precision.** `float16`, `bfloat16` and `torch.autocast` are tested only for `edge_index` inputs with the built-in `"rk4"` solver, with and without attention.

  - The `torchdiffeq` solvers and `adjoint=True` are not tested in reduced precision. The docstring recommends `float32` for them, because the time grid has the dtype of `x`.
  - Sparse adjacency inputs may fail in reduced precision, because PyTorch's sparse matrix products do not support all half-precision cases (*e.g.*, CSR on CPU in `bfloat16`); the docstring recommends `edge_index` there.
  - Attention scores are computed in `float32`, so the coefficients stay finite for all finite `float16` projections, but not necessarily for extremely large `bfloat16` ones. Under `torch.autocast`, they then take the dtype of `x`.

  Source: the `KuramotoConv` docstring on `892293071`.

- **Released-code settings that are not implemented:**

  - cosine and Pearson attention (PubMed, Amazon Photo);
  - batch normalization after the encoder, and test-time early stopping of the integration (ogbn-arxiv);
  - the guard that aborts after 10,000 vector-field evaluations.

  Source: [PR_DESCRIPTION.md](PR_DESCRIPTION.md), "Paper equation vs. released code" (last sentence).

### Of the checks

- **PyG's own CI has not run on the PR.** As of 2026-12-10, no GitHub Actions workflow has reported on `#10957`, including the new `testing_kuramoto.yml`. Workflows from a first-time contributor need a maintainer's approval. The workflow file passed only `check-yaml` and `yamllint` (jobs Z to Z5, `yaml_*.log`). The two external checks on the PR, pre-commit.ci and the Read the Docs build, pass on `892293071`.

- **Full test suite.** Job Z ran PyG's suite (`pytest test/ -m "not rag and not dataset"`, the PR CI's selection) on `25e47d72c` and on its base `ea2c5f62d`.

  - Both runs hit the 135-minute limit at the same test, `test/nn/models/test_basic_gnn.py::test_gat[lstm-...]`, so the rest of the suite did not run on either tree.
  - Over the 5,132 tests that have a result on both trees, there are 0 regressions. 3 tests fail on both trees because of the environment.
  - It was not rerun on `cc5a7d466`, `328874e26`, `bf0110fdf` or `892293071`, which change nothing outside `torch_geometric/contrib`, its tests, examples/contrib, the CHANGELOG and the CI workflow.

  Source: [`results/sherlock_Z/`](results/sherlock_Z/README.md), full-suite section.

- **sparse_tensor_check:** 5 of its 9 float64 comparisons miss the script's strict 1e-10 threshold, by 2e-9 to 2e-6 (jobs Z to Z5, `sparse_tensor_check.log`). All six runs miss on the same 5 comparisons, by the same order of magnitude; the second digit varies between runs (*e.g.* 2.1e-6 in jobs Z and Z3, 2.0e-6 in jobs Z2, Z3b, Z4 and Z5). The r8 code that these float64 comparisons run differs only by casts to the dtype of `x` (no-ops in float64), argument checks and the copy of `solver_kwargs`, which leaves float64 results unchanged (see [`results/sherlock_Z3b/`](results/sherlock_Z3b/README.md) for the four commits after job Z3); r9 changes only docstrings of the layer.

  - They are the configurations whose coupling coefficients for a node sum to much more than one: up to 34.8 with source normalization, and 87.6 with random edge weights.
  - Job G shows that the gap comes from the conditioning of RK4 at step 1, not from an error of the sparse path. Perturbing the inputs by 1e-15 (relative) changes the `edge_index` outputs by the same order as the gap, and at step 0.02 the differences fall to at most 7e-16.

  Source: [EXPERIMENTS.md](EXPERIMENTS.md), "Validation of the submission" (the `sparse_tensor_check.py` row and the paragraph "The 5 comparisons that miss the threshold", with job G's table).

- **isort:** run directly, outside pre-commit, isort flags the import order of `torch_geometric/contrib/nn/models/__init__.py`, a file that PyG's pre-commit isort hook skips. All pre-commit hooks pass, "Sort imports" included.
  Source: jobs Z to Z5, `lint_isort.log` and `precommit.log`; as in [`results/sherlock_W/README.md`](results/sherlock_W/README.md), the `precommit.log` and `lint_*.log` bullets.

- **Experiments ran on earlier revisions.** Every experiment records the code revision it ran on ([EXPERIMENTS.md](EXPERIMENTS.md), "Code version."). This file's applicability table decides, per later commit, whether that commit can change those results.

  - Three commits can change earlier runs by floating-point rounding: `f2f65d0f9` (edge reordering), and `b581d4d16` and `01cc84794` (squareplus and mean-field formulas).
  - Seven commits change only paths that no experiment used: `8145167d1`, `543651906` and `5f1b57fe5`, and in r8 `07a0fd44a`, `1fddee816`, `4d855b111` and `3b912f91c` (edge weights or sparse values of another dtype than `x` together with duplicate edges, graphs without nodes or edges, and `torch.autocast`). The other commits cannot change the results.
  - The affected runs were not rerun:
    - `f2f65d0f9` merges duplicate edges, and the experiments' graphs have none (job Z pretest `55322930`). To merge them, it sorts every edge list by source node. That reorders only the edge lists not already in that order:

      - the flipped `edge_index` of `compare_official.py` and `ablation.py`;
      - `kuramoto_official` on the directed WebKB graphs in `other_datasets.py`;
      - the edge lists of `system_identification.py` and `trajectory_prediction.py`.

      Only the order of each node's sum changes.

    - `b581d4d16` and `01cc84794` rewrite two formulas in mathematically equal forms:

      - squareplus, first as 2/(hypot − x), then as PyG's softmax of asinh(x/2), since log squareplus(x) = asinh(x/2);
      - the mean-field magnitude, as `vector_norm`.

      Per `01cc84794`'s commit message, ordinary float32/float64 scores agree with the previous formula to 1 ulp. The rewrites affect the official-option runs, all of which predate `b581d4d16`:

      - `compare_official.py`, `ablation.py` `OFFICIAL` and `other_datasets.py` `kuramoto_official`;
      - these ran on `ab160ff54` (jobs A–H), `8b3c02a33` (jobs J–N, *e.g.* jobs K and M on ogbn-arxiv) and `e0cd40a4e` (jobs P and Q, *e.g.* job Q on ogbn-arxiv).
  - The unit tests against the dense reference were rerun on later revisions: jobs Q2, S, W, Z, Z2, Z3, Z3b, Z4 and Z5.

  Sources: this file's applicability table, rows `f2f65d0f9`, `b581d4d16`, `01cc84794`, `8145167d1`, `543651906`, `5f1b57fe5`, `07a0fd44a`, `1fddee816`, `4d855b111` and `3b912f91c`; [EXPERIMENTS.md](EXPERIMENTS.md), "Code version." and "ogbn-arxiv".

## Open items

- `#10957` is a draft. It is marked ready for review only when the authors decide.
- PyG's GitHub Actions workflows, including `testing_kuramoto.yml`, have not run on `#10957`; they need a maintainer's approval (see "Remaining limitations").
