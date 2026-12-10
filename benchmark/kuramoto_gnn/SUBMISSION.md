# Submission Manifest

This manifest reconciles the submitted PyG `KuramotoConv`/`KuramotoGNN` implementation (`pyg-team/pytorch_geometric#10957`, a draft), the benchmark/evidence branch (`kuramoto-gnn-comparison`), and the blog post (`blog-rewrite`). The submitted code is `cc5a7d466`: the head of `#10957` (branch `kuramoto-gnn` of `SydneyBlu/kuramoto-gnn`) and the commit that job Z2 validated. The benchmark runs used layer commits `ab160ff54`, `8b3c02a33`, `e0cd40a4e` and `8145167d1`. The layer changes since then leave their numbers unchanged on the paths they used, except that three commits can change some of them by floating-point rounding (`f2f65d0f9`, `b581d4d16` and `01cc84794`; see the applicability table below and "Remaining limitations").

## Artifacts and checks

| Artifact | Branch & commit | Where | What it contains | Checks that apply |
| --- | --- | --- | --- | --- |
| Implementation (submitted) | `kuramoto-gnn` at `cc5a7d466` (`final-pr`): `44530c8e7` plus the review rounds r3–r7 (`44530c8e7..cc5a7d466`; see the applicability table) | `pyg-team/pytorch_geometric#10957` (draft); fork & public `kuramoto-gnn` | [KuramotoConv](../../torch_geometric/contrib/nn/conv/kuramoto_conv.py), [KuramotoGNN](../../torch_geometric/contrib/nn/models/kuramoto_gnn.py), [example](../../examples/contrib/kuramoto_gnn.py), [oscillator example](../../examples/contrib/kuramoto_oscillators.py), tests, docs, CI workflow `testing_kuramoto.yml`, [CHANGELOG](../../CHANGELOG.md) | Job Z2 ([`results/sherlock_Z2/`](results/sherlock_Z2/README.md)): validation `55393561`, GPU `55393562`, blog `55396047`; PyG's full test suite ran in job Z on `25e47d72c` ([`results/sherlock_Z/`](results/sherlock_Z/README.md), `55364376`) |
| Benchmark / evidence | `kuramoto-gnn-comparison` at the commit that contains this file | `fork` & `public` `kuramoto-gnn-comparison` | [README](README.md), [EXPERIMENTS](EXPERIMENTS.md), [PR_DESCRIPTION](PR_DESCRIPTION.md), scripts, [results/](results/) | Jobs A–H (`ab160ff54`; README on `114e95ed1`, bitwise identical), J–N (`8b3c02a33`), P/Q/R (`e0cd40a4e`), S/T (`8145167d1`); see [EXPERIMENTS.md](EXPERIMENTS.md#L13). These are the experiments; the validation runs (I, O, Q, Q2, …, W, Z, Z2) are listed under [Validation of the submission](EXPERIMENTS.md#validation-of-the-submission) and below |
| Blog post | `d2e13306d` (branch `final-blog-z2`), for `blog-rewrite` | `SydneyBlu/kuramoto-gnn` (`blog-rewrite`) | `blog/index.html`, figures, `blog/medium/index.html`, `blog/kuramoto_tutorial.ipynb`, `blog/validation/` | Job Z2 `55396047` ([`blog/`](results/sherlock_Z2/blog/)) checked `a70c86b86` against `cc5a7d466`; `d2e13306d` adds that check's records to `blog/validation/` and leaves the 11 code blocks unchanged. The post installs the `kuramoto-gnn` branch instead of a pinned commit |

- **8145167d1** ([EXPERIMENTS.md](EXPERIMENTS.md#validation-of-the-submission)): job S `55243430` ([`results/sherlock_S/validate/`](results/sherlock_S/validate/): `pytest` `FULL_TEST=1` 60 passed, `mypy` `linting.yml` same 9 base errors/0 new & strict 0 issues, Sphinx `-W` no new warnings, `pre-commit` passed, example CPU & `--sparse`); job `55284731` ([`results/sherlock_S/validate3/`](results/sherlock_S/validate3/): `torch_sparse` `pytest` 60 passed, `sparse_conditioning_check` explains the 5 ill-conditioned `sparse_tensor_check` cases); job V `55288535`/`55289040` ([`results/sherlock_V/step1/`](results/sherlock_V/step1/), [`step2/`](results/sherlock_V/step2/): blog `6e394490c` code blocks via [`snippet_test.py`](snippet_test.py), blog example, fresh-clone install from public `kuramoto-gnn`).
- **44530c8e7** ([`results/sherlock_W/`](results/sherlock_W/README.md)): job W (`55311503`, [`validate/`](results/sherlock_W/validate/)) passed `pytest` `FULL_TEST=1` (63 passed, without and with `torch_sparse` 0.6.18), `mypy` per `linting.yml` (same 9 base errors, none new), strict `mypy` on both modules, Sphinx `-W` (no new warnings), `pre-commit` with real hooks, and the example with/without `--sparse` (reproducible with `--seed`). It exited 1 on the same two items as job S (offline `isort` flags upstream import order while `pre-commit` `isort` passed; `sparse_tensor_check` flags the same 5 ill-conditioned cases documented in [PR_DESCRIPTION.md](PR_DESCRIPTION.md)). `sparse_conditioning_check` crashed on a stale script copy; its rerun with this branch's scripts (`55315204`, [`sparse/`](results/sherlock_W/sparse/)) passed, again with 63 tests passing under `torch_sparse`. The blog's code blocks at `987415195` passed against `44530c8e7` (`55312220`, [`blog/`](results/sherlock_W/blog/)).
- **25e47d72c** ([`results/sherlock_Z/`](results/sherlock_Z/README.md)): job Z passed `pytest` `FULL_TEST=1` (205 passed and 12 skipped without `torch_sparse`, 217 passed with it; on the GPU 220 passed and 12 skipped, including the 9 reduced-precision and autocast cases on `cuda:0`), `mypy` per `linting.yml` (same 9 base errors, none new), strict `mypy`, Sphinx `-W` (no new warnings), `pre-commit`, both examples, the benchmark-import and duplicate-edge checks, and the blog checks of `d569a28fb`. PyG's whole test suite (`55364376`) has no regression over the 5,132 tests that ran on both the PR tree and its base before the time limit (see "Remaining limitations").
- **cc5a7d466** ([`results/sherlock_Z2/`](results/sherlock_Z2/README.md)): job Z2 reran job Z's checks except the full suite: 214 passed and 12 skipped without `torch_sparse`, 226 passed with it, 229 passed and 12 skipped on the GPU (the 9 new overflow tests account for the differences); `mypy`, strict `mypy`, Sphinx `-W`, `pre-commit` and the examples as in job Z; the blog at `a70c86b86` passed its snippet, notebook and `validate.py` checks. In both jobs the only failing steps were the known ones: the offline `isort` false positive, the 5 ill-conditioned `sparse_tensor_check` comparisons, and `mypy` and Sphinx exiting 1 on the PR tree and its base alike, with no new errors or warnings.

## Do earlier experiments apply up to `cc5a7d466`?

Layer commits in `ab160ff54..cc5a7d466` (`torch_geometric/contrib`; commits that change only tests, CI or the example are listed after the table):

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

Commits outside `torch_geometric/contrib`: `c1158cab9` (the example restores the weights of its best validation epoch), `54c352df8` (the example's explicit `--sparse-backend`) and `60a88c0f9` (`torch_geometric.device` in the example) change the example's own output, which the blog reports and job Z re-checks; `fc6d6adb4` changes only the final print of `examples/contrib/kuramoto_oscillators.py`; `00be38b5a` adds the CI workflow and `cc5a7d466` narrows its triggers and smoke-runs the examples; `ab1b6ae28` and `25e47d72c` change tests only.

## Tested environments

Values come from each run's own `versions.log`. The torch_sparse and torch_scatter versions come from that run's `sparse_install.log`. Logs: [`results/sherlock_Z/`](results/sherlock_Z/README.md) and [`results/sherlock_Z2/`](results/sherlock_Z2/README.md). All runs were on Sherlock (Stanford) with the `py-pytorch/2.10.0_py314` module stack.

- **Job Z on `25e47d72c`** (blog `d569a28fb`):
  - validation, job `55364086` (`normal`, CPU, 4 threads): Python 3.14.2, PyTorch 2.10.0, NumPy 2.3.5, SciPy 1.16.3, GCC 12.4.0, mypy 2.4.1, sphinx-build 9.2.0. torchdiffeq was installed (no torchdiffeq skips in `pytest.log`); its version is not in this run's `versions.log`. The SparseTensor steps used torch_sparse 0.6.18 and torch_scatter 2.1.2, built from `pytorch_sparse` `ef897d8a0` and `pytorch_scatter` `f514c10f9`.
  - GPU, job `55364377` (`dev`): NVIDIA A30 MIG 1g.6gb, Python 3.14.2, PyTorch 2.10.0 with CUDA, torchdiffeq 0.2.5. The GPU `pytest` ran without torch_sparse; a second `pytest` ran with torch_sparse 0.6.18 (CPU build, GPU hidden).
  - blog check, job `55364378` (`normal`, CPU): Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5, SciPy 1.16.3.
- **Job Z2 on `cc5a7d466`**:
  - GPU, job `55393562` (`dev`): NVIDIA A30 MIG 1g.6gb, Python 3.14.2, PyTorch 2.10.0 with CUDA, torchdiffeq 0.2.5. The second `pytest` ran with torch_sparse 0.6.18 (CPU build, GPU hidden).
  - blog check of blog `a70c86b86`, job `55396047` (`normal`, CPU, 4 threads): Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5, SciPy 1.16.3. The blog installs the PR branch (`-b kuramoto-gnn`), which was at `cc5a7d466` when the job ran ([`blog/`](results/sherlock_Z2/blog/)).
  - the same check of blog `7a0a057ba`, which pins `cc5a7d466`, job `55394523` (`normal`, CPU): the same versions ([`blog_pinned/`](results/sherlock_Z2/blog_pinned/)).
  - validation, job `55393561` (`normal`, CPU, 4 threads): the same versions as job Z's validation: Python 3.14.2, PyTorch 2.10.0, NumPy 2.3.5, SciPy 1.16.3, GCC 12.4.0, mypy 2.4.1, sphinx-build 9.2.0. torchdiffeq was installed (no torchdiffeq skips in `pytest.log`); its version is not in this run's `versions.log`. The SparseTensor steps used torch_sparse 0.6.18 and torch_scatter 2.1.2, built from the same `pytorch_sparse` and `pytorch_scatter` commits ([`validate/`](results/sherlock_Z2/validate/)).
- **Not tested:** other Python or PyTorch versions, macOS, Windows, and other GPUs.

## Remaining limitations

### Of the code

- **Sparse inputs on large graphs.** With attention, PyTorch backpropagates to the values of a `torch.sparse` matrix through a dense N × N gradient (as of PyTorch 2.10; about 107 GiB on ogbn-arxiv). `edge_index` or `torch_sparse.SparseTensor` input avoids it.
  Sources: the `KuramotoConv` docstring; [PR_DESCRIPTION.md](PR_DESCRIPTION.md), "Known limitations" › "Sparse inputs on large graphs"; [EXPERIMENTS.md](EXPERIMENTS.md), "ogbn-arxiv".

- **Reduced precision.** `float16`, `bfloat16` and `torch.autocast` are tested only for `edge_index` inputs with the built-in `"rk4"` solver, with and without attention.

  - The `torchdiffeq` solvers and `adjoint=True` are not tested in reduced precision. The docstring recommends `float32` for them, because the time grid has the dtype of `x`.
  - Native sparse matrices on CPU need `float32` or `float64`.

  Source: the `KuramotoConv` docstring on `cc5a7d466`.

- **Released-code settings that are not implemented:**

  - cosine and Pearson attention (PubMed, Amazon Photo);
  - batch normalization after the encoder, and test-time early stopping of the integration (ogbn-arxiv);
  - the guard that aborts after 10,000 vector-field evaluations.

  Source: [PR_DESCRIPTION.md](PR_DESCRIPTION.md), "Paper equation vs. official implementation" › "Not implemented"; also "Known limitations" › "Not ported".

### Of the checks

- **PyG's own CI has not run on the PR.** As of 2026-12-10, no GitHub Actions workflow has reported on `#10957`, including the new `testing_kuramoto.yml`. Workflows from a first-time contributor need a maintainer's approval. The workflow file passed only `check-yaml` and `yamllint` (jobs Z and Z2, `yaml_*.log`). The two external checks on the PR, pre-commit.ci and the Read the Docs build, pass on `cc5a7d466`.

- **Full test suite.** Job Z ran PyG's suite (`pytest test/ -m "not rag and not dataset"`, the PR CI's selection) on `25e47d72c` and on its base `ea2c5f62d`.

  - Both runs hit the 135-minute limit at the same test, `test/nn/models/test_basic_gnn.py::test_gat[lstm-...]`, so the rest of the suite did not run on either tree.
  - Over the 5,132 tests that have a result on both trees, there are 0 regressions. 3 tests fail on both trees because of the environment.
  - It was not rerun on `cc5a7d466`, which changes nothing outside `torch_geometric/contrib`, its tests, examples/contrib and the CI workflow.

  Source: [`results/sherlock_Z/`](results/sherlock_Z/README.md), full-suite section.

- **sparse_tensor_check:** 5 of its 9 float64 comparisons miss the script's strict 1e-10 threshold, by 2e-9 to 2e-6 (jobs Z and Z2, `sparse_tensor_check.log`). Both runs miss on the same 5 comparisons, by the same order of magnitude; the second digit varies between runs on different nodes (*e.g.* 2.1e-6 in job Z and 2.0e-6 in job Z2).

  - They are the configurations whose coupling coefficients for a node sum to much more than one: up to 34.8 with source normalization, and 87.6 with random edge weights.
  - Job G shows that the gap comes from the conditioning of RK4 at step 1, not from an error of the sparse path. Perturbing the inputs by 1e-15 (relative) changes the `edge_index` outputs by the same order as the gap, and at step 0.02 the differences fall to at most 7e-16.

  Source: [EXPERIMENTS.md](EXPERIMENTS.md), "Validation of the submission" (the `sparse_tensor_check.py` row and the paragraph "The 5 comparisons that miss the threshold", with job G's table).

- **isort:** run directly, outside pre-commit, isort flags the import order of `torch_geometric/contrib/nn/models/__init__.py`, a file that PyG's pre-commit isort hook skips. All pre-commit hooks pass, "Sort imports" included.
  Source: jobs Z and Z2, `lint_isort.log` and `precommit.log`; as in [`results/sherlock_W/README.md`](results/sherlock_W/README.md), the `precommit.log` and `lint_*.log` bullets.

- **Experiments ran on earlier revisions.** Every experiment records the code revision it ran on ([EXPERIMENTS.md](EXPERIMENTS.md), "Code version."). This file's applicability table decides, per later commit, whether that commit can change those results.

  - Three commits can change earlier runs by floating-point rounding: `f2f65d0f9` (edge reordering), and `b581d4d16` and `01cc84794` (squareplus and mean-field formulas).
  - Three commits change only paths that no experiment used: `8145167d1`, `543651906` and `5f1b57fe5`. The other commits cannot change the results.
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
  - The unit tests against the dense reference were rerun on later revisions: jobs Q2, S, W, Z and Z2.

  Sources: this file's applicability table, rows `f2f65d0f9`, `b581d4d16`, `01cc84794`, `8145167d1`, `543651906` and `5f1b57fe5`; [EXPERIMENTS.md](EXPERIMENTS.md), "Code version." and "ogbn-arxiv".

## Open items

- `#10957` is a draft. It is marked ready for review only when the authors decide.
- PyG's GitHub Actions workflows, including `testing_kuramoto.yml`, have not run on `#10957`; they need a maintainer's approval (see "Remaining limitations").
