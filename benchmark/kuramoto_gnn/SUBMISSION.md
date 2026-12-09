# Submission Manifest

This manifest reconciles the submitted PyG `KuramotoConv`/`KuramotoGNN` implementation (`pyg-team/pytorch_geometric#10957`, currently a draft), the benchmark/evidence branch (`kuramoto-gnn-comparison`), and the blog post (`blog-rewrite`). **Rule:** `<FINAL_CODE>` is the exact commit verified by the final validation run, and the PR (`SydneyBlu/kuramoto-gnn` branch `kuramoto-gnn`, `#10957`) is updated to `<FINAL_CODE>` before marking it ready. The benchmark runs used layer commits `ab160ff54`, `8b3c02a33`, `e0cd40a4e` and `8145167d1`. The layer changes since then leave their numbers unchanged on the paths they used, with one exception: the official-option runs use `normalization="squareplus"`, which `b581d4d16` evaluates with an equal but differently rounded formula, and they were not re-run afterwards (see the table below).

## Artifacts and checks

| Artifact | Branch & commit | Where | What it contains | Checks that apply |
| --- | --- | --- | --- | --- |
| Implementation (submitted) | `kuramoto-gnn` at `<FINAL_CODE>` (candidates above `44530c8e7`: `r3-docs` `7da4142e4` docstring-only solver guidance; `r3-code` fixes in progress in another session) | `pyg-team/pytorch_geometric#10957` (draft); fork & public `kuramoto-gnn` | [KuramotoConv](../../torch_geometric/contrib/nn/conv/kuramoto_conv.py), [KuramotoGNN](../../torch_geometric/contrib/nn/models/kuramoto_gnn.py), [example](../../examples/contrib/kuramoto_gnn.py), tests, docs, [CHANGELOG](../../CHANGELOG.md) | Final validation on `<FINAL_CODE>` **pending** (job W bundle + blog snippet test) |
| Implementation (public PR head) | `public/kuramoto-gnn` at `0ce779764` (`8145167d1` + CHANGELOG PR#) | `SydneyBlu/kuramoto-gnn` & `#10957` | Current draft PR tree | `8145167d1`: job S `55243430` ([validate/](results/sherlock_S/validate/)), job `55284731` ([validate3/](results/sherlock_S/validate3/)), job V `55288535`/`55289040` ([sherlock_V/](results/sherlock_V/)) |
| Implementation (fork head) | `fork/kuramoto-gnn` at `44530c8e7` | `SydneyBlu/pytorch_geometric` | `0ce779764` + input-shape validation & example `--seed` | Job W `55311503` (cluster logs not in repo), blog snippet `55312220`; `sparse_conditioning_check` rerun `55315204` **pending** |
| Benchmark / evidence | `kuramoto-gnn-comparison` at `fb893b836` (+ this manifest) | `fork` & `public` `kuramoto-gnn-comparison` | [README](README.md), [EXPERIMENTS](EXPERIMENTS.md), [PR_DESCRIPTION](PR_DESCRIPTION.md), scripts, [results/](results/) | Jobs A–H (`ab160ff54`; README on `114e95ed1`, bitwise identical), J–N (`8b3c02a33`), P/Q/R (`e0cd40a4e`), S/T (`8145167d1`); see [EXPERIMENTS.md](EXPERIMENTS.md#L13) |
| Blog post | `blog-rewrite` at `<FINAL_BLOG>` (verified local: `r3-blog` `314fa5f93`, to fast-forward into `blog-rewrite`; pushed `blog` on fork/public is older at `ef1549090`) | `SydneyBlu/kuramoto-gnn` (`blog` / `blog-rewrite`) | `blog/index.html`, figures, `blog/medium/index.html` | Job V checked `6e394490c` vs `8145167d1`; `55312220` checked snippets vs `44530c8e7`; `<FINAL_BLOG>` check pending |

- **8145167d1** ([EXPERIMENTS.md](EXPERIMENTS.md#validation-of-the-submission)): job S `55243430` ([`results/sherlock_S/validate/`](results/sherlock_S/validate/): `pytest` `FULL_TEST=1` 60 passed, `mypy` `linting.yml` same 9 base errors/0 new & strict 0 issues, Sphinx `-W` no new warnings, `pre-commit` passed, example CPU & `--sparse`); job `55284731` ([`results/sherlock_S/validate3/`](results/sherlock_S/validate3/): `torch_sparse` `pytest` 60 passed, `sparse_conditioning_check` explains the 5 ill-conditioned `sparse_tensor_check` cases); job V `55288535`/`55289040` ([`results/sherlock_V/step1/`](results/sherlock_V/step1/), [`step2/`](results/sherlock_V/step2/): blog `6e394490c` code blocks via [`snippet_test.py`](snippet_test.py), blog example, fresh-clone install from public `kuramoto-gnn`).
- **44530c8e7** (cluster logs only, not committed): job W (`55311503`) passed `pytest` `FULL_TEST=1` (63 passed, without and with `torch_sparse` 0.6.18), `mypy` per `linting.yml` (same 9 base errors, none new), strict `mypy` on both modules, Sphinx `-W` (no new warnings), `pre-commit` with real hooks, and the example with/without `--sparse` (reproducible with `--seed`). It exited 1 on the same two items as job S (offline `isort` flags upstream import order while `pre-commit` `isort` passed; `sparse_tensor_check` flags the same 5 ill-conditioned cases documented in [PR_DESCRIPTION.md](PR_DESCRIPTION.md)). `sparse_conditioning_check` crashed due to a stale script copy (rerun `55315204` **pending**); the blog snippet test against `44530c8e7` passed (`55312220`).

## Do earlier experiments apply up to `44530c8e7`?

Layer commits in `ab160ff54..44530c8e7` (`torch_geometric/contrib`):

| Commit | One-line summary | Can it change the numbers of experiments run on earlier commits? |
| --- | --- | --- |
| `8b3c02a33` | Add strict `mypy` annotations, `isinstance(..., SparseTensor)`, signature/docstring edits | **no**: types, equivalent `isinstance` checks, formatting, and docstrings only |
| `e0cd40a4e` | Note quadratic `torch.sparse` backward memory in `KuramotoConv` docstring | **no**: docstring-only in `torch_geometric/contrib` |
| `4fe7a74ed` | Validate `aggr`, `decomposed_layers`, positive `in_channels`/`heads`/`attention_channels` | **no**: validation errors for invalid inputs, tests, and docstrings only |
| `b581d4d16` | Rewrite `squareplus` (`2/(hypot-x)`, `clamp_min(tiny)`), `vector_norm` mean-field `r`, reset `act` | **float32 rounding on a path the official-option runs used**: `normalization="squareplus"` now uses the equal form `2 / (hypot(x, 2) - x)` and a clamped group sum, which differ materially only for scores about 1e4 or more below the group maximum or for tiny group sums. The official-option runs (jobs A–H, P–R) were not re-run after this commit. `mean_field=True` is unchanged wherever `r >= 1e-6`, and the `act` reset affects only learnable activations (every run used ReLU). |
| `08ad2b28d` | Include query and key biases in `KuramotoConv` docstring attention formula | **no**: docstring-only |
| `8145167d1` | Add `batch` for `squareplus`; disallow `edge_weight` with `attention=True`; cast weights to `x.dtype`; check finite `time`/`step_size` and `node_dim=0` | **only for a non-default path**: `normalization="squareplus"` with `batch`, `edge_weight` with `attention=True` (neither passed in any benchmark), or mixed-dtype `edge_weight`/sparse values with `attention=False` (sysid/held-out used `float64`) |
| `44530c8e7` | Validate `x`, `omega`, and `edge_weight` shapes in `KuramotoConv.forward`; add `--seed` to example | **no**: validation errors for invalid input shapes and docstrings only |

Candidate `7da4142e4` (`r3-docs`) is docstring-only (**no**); `r3-code` changes are not yet in this repository view.

## Pending before submission

- Finalize `r3-code` + `r3-docs` into `<FINAL_CODE>` on `kuramoto-gnn` (and check applicability if `<FINAL_CODE>` changes layer math).
- Commit job W (`55311503`, `55312220`, `55315204`) logs to `results/` so the manifest is self-contained, and run the final validation on `<FINAL_CODE>` (job W bundle: `pytest` with/without `torch_sparse`, `mypy`, Sphinx `-W`, `pre-commit`, example, `sparse_tensor_check` + `sparse_conditioning_check`; plus blog snippet test) and commit its logs.
- Update `public/kuramoto-gnn` and PR `#10957` to `<FINAL_CODE>`, and mark the PR ready for review only when the authors say so.
- Fast-forward `r3-blog` (`314fa5f93`) into `blog-rewrite`, finalize `<FINAL_BLOG>`, and push `blog` / `blog-rewrite`.
