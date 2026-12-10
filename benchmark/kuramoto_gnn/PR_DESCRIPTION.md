# PR description

Opened as [pyg-team/pytorch_geometric#10957](https://github.com/pyg-team/pytorch_geometric/pull/10957), titled "Add `KuramotoConv` and `KuramotoGNN` to `torch_geometric.contrib`". Everything below the line is the PR body for the final commit `328874e26`, as posted on the PR on 2026-12-10. Do not link the blog before it is published.
Submission manifest: see [`SUBMISSION.md`](SUBMISSION.md) for the submitted revisions, validation checks, and experiment applicability.

---

## Summary

This PR adds the Kuramoto oscillator operator and model from [From Coupled Oscillators to Graph Neural Networks: Reducing Over-smoothing via a Kuramoto Model-based Approach](https://arxiv.org/abs/2311.03260) (Nguyen et al., AISTATS 2024) to `torch_geometric.contrib`. The model treats node features as the phases of coupled oscillators with natural frequencies `Ω = X(0)`. The paper argues that this lets nodes synchronize in frequency instead of collapsing to a common phase, which reduces over-smoothing at long integration times.

* `torch_geometric.contrib.nn.conv.KuramotoConv`, a `MessagePassing` layer that integrates
  `dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)` from `X(0)` to `X(T)` and returns `X(T)`.
* `torch_geometric.contrib.nn.models.KuramotoGNN`: a linear encoder, one `KuramotoConv`, an activation (ReLU by default), and a linear decoder, as in the paper.
* `examples/contrib/kuramoto_gnn.py`: node classification on Cora or another Planetoid dataset with `edge_index`, native PyTorch CSR (`--sparse`) or `torch_sparse.SparseTensor` (`--sparse-backend torch_sparse`, which requires `torch_sparse` and exits with a usage error without it) input. It restores the weights of the best validation epoch, and takes `--seed` and `--checkpoint`.
* `examples/contrib/kuramoto_oscillators.py`: the classical Kuramoto model on KarateClub, and recovery of a coupling strength by gradient descent through the solver.
* Tests in `test/contrib/nn/conv/test_kuramoto_conv.py` and `test/contrib/nn/models/test_kuramoto_gnn.py`, entries in `examples/contrib/README.md` and `CHANGELOG.md`, and `edge_update` added to the excluded members in `docs/source/modules/contrib.rst` (the classes are documented through its existing `automodule` entries).
* `.github/workflows/testing_kuramoto.yml`: a CI job that triggers only on changes to the Kuramoto files. It installs `torchdiffeq`, checks that `torch_sparse` is present, runs the two Kuramoto test files with `FULL_TEST=1` (failing if any `torchdiffeq` test is skipped), and smoke-runs both examples. PyG's workflows do not install `torchdiffeq`, so they skip those tests. Only two commits touch this file (`00be38b5a`, `cc5a7d466`), so it can be dropped if maintainers prefer.

No new required dependencies. The experiments behind the findings below are documented in [EXPERIMENTS.md](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md), with scripts and raw logs on the [`kuramoto-gnn-comparison`](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn) branch of SydneyBlu/kuramoto-gnn. A blog post explaining the method and the implementation will be linked here once it is published.

## Public API

```python
from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.contrib.nn.models import KuramotoGNN

conv = KuramotoConv(64, coupling=1.0, time=8.0, method='rk4', step_size=1.0,
                    heads=8)
out = conv(x, edge_index)               # x: [num_nodes, 64] -> [num_nodes, 64]
out = conv(x, adj_t)                    # torch.sparse or SparseTensor input
out = conv(x, edge_index, omega=omega)  # custom natural frequencies
out, (index, alpha) = conv(x, edge_index, return_attention_weights=True)

conv = KuramotoConv(64, attention=False)  # the classical Kuramoto model
out = conv(x, edge_index, edge_weight)    # coupling coefficients a_ij

model = KuramotoGNN(dataset.num_features, 64, dataset.num_classes, time=8.0,
                    input_dropout=0.5, dropout=0.5, heads=8)
logits = model(data.x, data.edge_index)  # [num_nodes, num_classes]
```

In `KuramotoConv.forward(x, edge_index, edge_weight=None, batch=None, *, omega=None, return_attention_weights=None)`, `omega` and `return_attention_weights` are keyword-only. `KuramotoGNN` forwards every argument it does not use itself (e.g. `heads`, `method`, `adjoint`) to `KuramotoConv`, and accepts `in_channels=-1` for lazy initialization. Its `forward(x, edge_index, edge_weight=None, batch=None, *, omega=None)` passes `edge_weight`, `batch` and keyword-only natural frequencies (in the hidden space) to the layer. `return_attention_weights=True` returns the coefficients `a_ij` actually used in the ODE (after self-loops and duplicate merging, averaged over heads) in the input's format, as `GATConv` does; it requires `attention=True`. Both docstrings include usage examples, a recommended starting configuration (K = 1, RK4 with step size 1, T = 4–8), and the arguments grouped into the paper's model, numerical controls, and released-code variants.

## Integration with PyG

* `KuramotoConv` subclasses `MessagePassing` (`aggr='add'`, `node_dim=0`; other values raise a `ValueError`) and follows its conventions. With the default `flow="source_to_target"`, node `i` is coupled to the sources `j` of edges `(j, i)`, i.e. messages flow from `edge_index[0]` to `edge_index[1]`. Sparse inputs use PyG's transposed layout, as returned by `ToSparseTensor`: entry `(i, j)` holds the coupling of node `i` to node `j`.
* **Attention.** The coefficients `a_ij` are computed once per forward pass, from `X(0)`, through the `edge_updater` / `edge_update` hook and `torch_geometric.utils.softmax` (normalized over each target's incoming edges and averaged over heads), and reused at every solver stage.
* **Coupling.** For `edge_index` inputs, `propagate` calls `message`, which computes `a_ij sin(x_j − x_i)` per edge. For sparse inputs, `message_and_aggregate` uses `sin(x_j − x_i) = sin x_j cos x_i − cos x_j sin x_i` to compute the coupling with a single `torch_geometric.utils.spmm` of `A` with `[sin X ‖ cos X]`, followed by elementwise operations, so no per-edge messages are materialized at each solver stage.
* **Edges.** Duplicate edges are merged the same way for every input format with `coalesce`: with attention, duplicates of an edge become one edge with one coefficient; without attention, their weights are summed in the dtype of `x` (edge weights and sparse values, including those of uncoalesced COO matrices, are cast to the dtype of `x` before merging, so that boolean duplicates are added rather than OR-ed, and float16 weights are summed in the precision of `x`). Edge indices of any integer dtype are cast to `int64` before merging, out-of-range or negative indices raise a `ValueError` (checked outside `torch.compile`), and an `EdgeIndex` whose `sparse_size` does not match `x` is rejected.
* **Configuration.** `aggr` must be `'add'`, `'sum'` or a `SumAggregation`, `node_dim=0` and `decomposed_layers=1`; other values raise a `ValueError` (`decomposed_layers` is checked again in `forward`, since it can be changed after construction). Sparse inputs with `flow="target_to_source"` raise a `ValueError` at the start of `forward`. PyG's explainability hook (`explain=True`) raises `NotImplementedError`, since merging reorders the edges relative to an edge mask. `method` is checked at construction: a name `torchdiffeq` does not know raises a `ValueError`, and a non-built-in method or `adjoint=True` without `torchdiffeq` raises an `ImportError` then, not at the first forward pass.
* **Utilities.** Self-loops come from `add_remaining_self_loops`. `torch.sparse` inputs are converted with `to_edge_index` and re-sorted into CSR order once per forward pass with `index_sort` and `index2ptr`. The linear layers are `torch_geometric.nn.dense.linear.Linear`, and the activation comes from `activation_resolver`.
* **Gradients.** By default, gradients flow to `X(0)` through all three of its roles: initial state, natural frequencies, and attention. With `adjoint=True`, the natural frequencies enter the vector field as a view (`omega.view_as(omega)`), so that `odeint_adjoint` does not count the path through the attention twice. A test checks adjoint against ordinary gradients.

## Supported inputs and solvers

* **Graphs:** `edge_index` (also as `EdgeIndex`) with optional `edge_weight`; `torch.sparse` COO, CSR and CSC matrices; and `torch_sparse.SparseTensor` when `torch_sparse` is installed. For sparse matrices, the values are the edge weights.
* **Coupling coefficients:** scaled dot-product attention (default), or, with `attention=False`, the edge weights or ones (the classical Kuramoto model on a weighted graph). Edge weights are used only with `attention=False` and are cast to the dtype of `x` before duplicate edges are merged. With `attention=True`, passing `edge_weight` raises a `ValueError` and the values of a sparse matrix are ignored; passing `edge_weight` together with a sparse matrix always raises one.
* **Mini-batches:** `forward` takes an optional `batch` vector, which only matters for `normalization="squareplus"`. Squareplus is not shift-invariant, and, as in the official code, the scores are shifted by their global maximum, so that without `batch` the coefficients of one graph depend on the other graphs of a mini-batch. With `batch`, each graph's scores are shifted by its own maximum, and each graph gets the coefficients it gets alone. Softmax attention normalizes each node's edges separately and does not need `batch`. Where `batch` is used (squareplus attention), negative entries raise a `ValueError` (checked outside `torch.compile`).
* **Natural frequencies:** `Ω = X(0)` by default, or any tensor of the same shape via `omega`.
* **Shapes and dtypes:** `x` must be a floating-point tensor of shape `[num_nodes, in_channels]`, `omega` the shape of `x`, and `edge_weight` the shape `[num_edges]`; other shapes raise a `ValueError` instead of being broadcast. `omega` and edge weights are cast to the dtype of `x`. Edge indices and `batch` must be integer tensors (cast to `int64`). Graphs without nodes return an empty output that keeps autograd connected to `x`, `omega`, the attention parameters and edge weights, for every solver, and on graphs without edges the adjoint method gives the attention parameters or edge weights zero gradients, as without it. `coupling` must be finite (zero and negative coupling are allowed).
* **Precision:** float32 and float64 everywhere. float16 and bfloat16 (also under `torch.autocast`) are tested on CPU and CUDA for `edge_index` inputs with the built-in `rk4` solver, with and without attention. For these dtypes, the attention scores, their normalization and the head average are computed in float32, so the coefficients stay finite as long as the scaled query–key dot products are finite in float32. This holds for all finite float16 projections, but not for extremely large bfloat16 ones, since bfloat16 has the exponent range of float32. Under `torch.autocast` (CPU or CUDA), the coefficients are computed in float32 and then take the dtype of `x` (float32 for float32 inputs). Squareplus is evaluated as `softmax(asinh(s / 2 - max / 2))`, so every group sums to one for all finite scores. `torchdiffeq` solvers and `adjoint=True` are not tested in reduced precision: their time grid has the dtype of `x`, so use float32 with them. Sparse adjacency inputs may fail in reduced precision, because PyTorch's sparse matrix products do not support every half-precision case (e.g. CSR on the CPU in bfloat16); use `edge_index` there.
* **Solvers:** built-in `euler` and `rk4` (the 3/8 rule, matching `torchdiffeq`'s `rk4`), whose last step is shortened to end exactly at `time`, and which work with `torch.compile`. Any other `torchdiffeq` method (e.g. the paper's `dopri5`) and `adjoint=True` go through `torchdiffeq.odeint` / `odeint_adjoint`. `solver_kwargs` is copied at construction and checked: the built-in solvers accept only the adjoint's backward options and raise a `ValueError` for any other option, fixed-grid methods take their step size from `step_size` (`options["step_size"]` raises a `ValueError`), and `func`, `y0`, `t`, `method` and `adjoint_params` cannot be passed. Of `torchdiffeq`'s other fixed-grid methods, only `implicit_adams` and `fixed_adams` use `rtol` and `atol`, which `torchdiffeq` otherwise ignores. `torchdiffeq` is optional, with a clear error if it is missing.

## Paper equation vs. official implementation

The layer defaults follow the paper's equation. The official code ([Fsoft-AIC/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach](https://github.com/Fsoft-AIC/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach)) differs in five settings, each available as an opt-in option and documented in the docstrings:

| Option | Official behavior |
| --- | --- |
| `mean_field=True` | mean-field coupling `r_i sin(φ_i − x_i)` with the phase sum `φ_i = Σ_j a_ij x_j` (a weighted average when `Σ_j a_ij = 1`), which matches the equation only when each node's coefficients sum to one and its neighbors' phases are close |
| `normalization="squareplus"` | squareplus instead of softmax attention (Cora), with the scores shifted by their global maximum (by each graph's maximum if `batch` is given) |
| `normalize_over="source"` | attention normalized over each source node's outgoing edges (Cora) |
| `detach_omega=True` | no gradient through `Ω` |
| `clamp=True` (`KuramotoGNN`) | `X(0)` clamped to `[0, π]` |

Exact agreement with the official code also requires two steps outside the layer: initializing the query and key weights to `1e-5`, and passing `edge_index.flip(0)` on directed graphs, since the official code aggregates into `edge_index[0]`. The `KuramotoGNN` docstring gives the complete recipe for the released Cora configuration.

**Not implemented:** cosine and Pearson attention (the official PubMed and Amazon Photo settings), batch normalization after the encoder and test-time early stopping of the integration (ogbn-arxiv), and the official guard that aborts after 10,000 evaluations of the vector field.

## Tests and checks

**Unit tests** (76 test functions, parametrized):
* agreement with a dense reference implementation of the equation, for both built-in solvers, both couplings, both normalizations, and both normalization directions;
* agreement of `edge_index`, `edge_weight`, `torch.sparse`, `EdgeIndex`, and `SparseTensor` inputs, including gradients with respect to the sparse values, and the casts of edge weights and sparse values (also of uncoalesced COO matrices with boolean and float16 duplicates) to the dtype of `x` before merging;
* squareplus attention, `KuramotoConv` and `KuramotoGNN` on a batch of two graphs against each graph alone, for both normalization directions, and squareplus for scores far below the maximum;
* directed graphs, the uncoupled case (`dx/dt = ω`), frequency synchronization of strongly coupled oscillators, shortening of the last step, invalid arguments (including a non-finite `time` or `step_size`, `edge_weight` with attention, and an `x`, `omega`, `edge_weight` or `batch` of the wrong shape, negative `batch` entries, `decomposed_layers` changed after construction, and `omega` or `return_attention_weights` passed positionally), and sparse size mismatches;
* the built-in solvers against `torchdiffeq`'s fixed-step solvers, adaptive solvers, adjoint against ordinary gradients, the adjoint on edgeless graphs, and `torch.compile`;
* `KuramotoGNN`, including clamping, edge weights, lazy initialization, a checkpoint round trip, `omega`, and argument validation;
* duplicate edges across all input formats, integer edge-index dtypes, out-of-range indices, `EdgeIndex` sizes, graphs without nodes (also with `dopri5` and the adjoint, including gradients of empty edge weights), genuine CSC inputs, solver-option validation, built-in vs. adjoint Euler/RK4, `gradcheck` for phases, frequencies, edge weights and attention parameters, the analytic uncoupled Jacobians, Euler/RK4 convergence orders against an exact two-oscillator solution, permutation equivariance and edge-order invariance, device parity (`withDevice`), reduced precision and autocast on CPU and CUDA (including the dtype of the coefficients under autocast, and attention dot products of ±160,000 that overflow float16 unless computed in float32, for both normalizations and directions), a sparse-layout × adjoint gradient matrix, real `Batch` / `DataLoader` batching, `return_attention_weights` in every input format, and the compiled backward pass.

The tests that use `torchdiffeq` are marked `@withPackage('torchdiffeq')`. PyG's own workflows do not install it and skip them; the added `testing_kuramoto.yml` job installs it and fails if any of them is skipped, and they also passed in the checks below.

**Agreement with the official code.** This was tested in one configuration only: Cora, the official options, T = 8, K = 0.9, and `dopri5`. The environment was adapted: the official code targets PyTorch 1.8.1 and PyG 1.7, and we ran it on PyTorch 2.14.1 (a 9-epoch check also on PyTorch 2.10) with the three `torch_sparse` / `torch_scatter` functions it calls replaced by PyG equivalents.
* With shared weights in eval mode, logits agree to 1.5e-5 (maximum absolute value 6.3), gradients of the training loss agree to 1e-8, and both take exactly 578 ODE function evaluations.
* Trained on the same 10 random splits, with the same initializations and dropout masks, the official code reaches 80.56 ± 1.50% and this PR with the official options 80.54 ± 1.49% (mean ± population std over the splits). Per-split differences are 0.10 points on average and at most 3 of 985 test nodes (0.3 points). With the paper equation, this PR reaches 81.61 ± 1.58%.

**Completed outside CI** (Stanford Sherlock; Python 3.14.2, PyTorch 2.10.0, `torchdiffeq` 0.2.5).

On the final commit `328874e26`:
* Tests on a GPU node (A30 MIG slice, `FULL_TEST=1`): 239 passed, 12 skipped (the `SparseTensor` cases; `torch_sparse` is not installed there). 23 cases ran on `cuda:0`, including all 9 reduced-precision and autocast cases and the 8 attention-overflow cases, and the `torch.compile` test passed. On a CPU node: 216 passed and 12 skipped without `torch_sparse`, and 228 passed with `torch_sparse` 0.6.18, including all 12 `SparseTensor` cases.
* Branch coverage of the GPU and `torch_sparse` runs combined: `kuramoto_conv.py` 99% (2 lines missed), `kuramoto_gnn.py` 100%.
* Strict `mypy` passes with and without `torch_sparse`. With PyG's own `mypy` settings, this tree and its base `ea2c5f62d` report the same 9 errors in 7 files, none in the PR's files. The Sphinx build adds no warnings, and the real `pre-commit` hooks pass.
* Both examples ran: `edge_index`, `--sparse`, and `--sparse-backend torch_sparse` (which exits with a usage error together with `--sparse` or without `torch_sparse`); 200 epochs with `--seed 0` restore validation/test accuracy 0.814/0.816 on the GPU and 0.818/0.815 on the CPU. `kuramoto_oscillators.py` and the `--seed` runs are deterministic. The workflow file passes `check-yaml` and `yamllint`.
* `SparseTensor` and CSR inputs agree with `edge_index` inputs on Cora in float64 to 6e-17 in logits and 5e-16 in relative gradients for attention normalized over target nodes. In settings whose coefficient sums are large (`normalize_over="source"`, or random edge weights) at RK4 step 1, they differ by 2e-9 to 2e-6, as much as `edge_index` inputs change under a relative input perturbation of 1e-15 (see EXPERIMENTS.md). Training for 50 epochs with `SparseTensor` and `edge_index` inputs reaches the same accuracy (81.5%).

On the earlier commit `25e47d72c` of this PR (the later commits change only the Kuramoto files: the layer, the model, both examples, their tests, the workflow and the `CHANGELOG.md` entry, whose tests and checks ran on the final commit above), the full PyG test suite (`pytest test/ -m "not rag and not dataset"`) ran on this tree and on its base `ea2c5f62d`. Both runs hit the job's 135-minute limit at the same test (`test/nn/models/test_basic_gnn.py::test_gat[lstm-...]`). Of the 5,132 tests that finished on both trees (everything before it, including `test/contrib`, `test/data`, `test/loader` and `test/nn/conv`), none regressed; 3 fail on both trees for environmental reasons. The rest of the suite did not run.

**Upstream CI.** On the first commit of this PR, the Read the Docs build and pre-commit.ci passed. The GitHub Actions workflows (Testing, Testing Kuramoto, Linting, Documentation, Changelog Enforcer, PR Labeler) are waiting for a maintainer to approve runs from a first-time contributor, so none of them, including the new Testing Kuramoto workflow, has run on GitHub yet. PyG's Testing workflow does not install `torchdiffeq` and skips those tests; Testing Kuramoto installs it and fails if any of them is skipped.

## Experimental findings

On the Planetoid public splits (3 seeds), KuramotoGNN keeps its accuracy at long integration times on Cora and PubMed. At T = 64, it reaches 80.9% on Cora and 78.9% on PubMed, while controls with zero natural frequencies (`Ω = 0`, with sine or with linear diffusion coupling) fall to 74–75% and 72%. On CiteSeer, the controls hold their accuracy too. Setting `Ω = 0` removes both the differences between the nodes' frequencies and the input-dependent driving term `Ω = X(0)`, so the controls do not isolate the effect of distinct frequencies. GCNII with 64 layers matches or beats KuramotoGNN at its best T on all three datasets. In our measurements, the controls do not get smoother beyond T = 8 as they lose accuracy, and the trained dynamics do not frequency-synchronize within T = 16, so the results do not isolate the paper's proposed mechanism. Neither this PR nor the official code reached the paper's reported Cora accuracy in our runs (81.39% and 81.26% against 85.18% at T = 12, K = 1).

A second, controlled study on commit `8145167d1` of this PR ([protocol](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/study/PROTOCOL.md), fixed before tuning; [results](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_S)) compared KuramotoGNN (K = 1, T = 4 to 32) with an MLP, GCNs of 2 to 16 layers, and the same module with zero coupling, all of hidden width 64 with a shared linear classifier and tuned on validation data with the same budget, over 10 seeds on Cora (homophilous) and Actor (heterophilous). On Cora, KuramotoGNN reached 80.9–82.0%, against 80.2% for the best of these GCNs (2 layers; 31.0% at 16 layers), 59.7% for the MLP, and 56.5–57.8% without coupling; its paired advantage over the 2-layer GCN was 0.6 to 1.8 points depending on T (the 95% interval at T = 4 includes zero). On Actor, KuramotoGNN (32.6–34.4%) was more accurate than every GCN (25.2–30.6%) but 1.5 to 2.5 points less accurate than the same module without coupling (35.2–35.9%), and below the MLP (36.2%). The GCNs are matched in width and tuning budget, not the tuned baselines of the literature, and the study covers two datasets.

The scripts, per-seed results, and raw logs are on a separate branch and are not part of this PR: [kuramoto-gnn-comparison/benchmark/kuramoto_gnn](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn) ([README](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/README.md), [EXPERIMENTS](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md), which also lists the code version of every experiment and the validation runs of earlier commits).

## Known limitations

* **Memory.** Direct backpropagation stores every solver stage, so memory grows linearly with `time / step_size`: on Cora (RK4, step size 1, CSR input, an A30 MIG slice), one training step peaks at 240 MiB at T = 8 and 1.3 GiB at T = 64. `adjoint=True` keeps it at 126 MiB, at about 35% more time per step.
* **Sparse inputs on large graphs.** Whenever the values of a `torch.sparse` matrix require gradients (with attention, or with trainable edge weights), PyTorch (2.10) backpropagates to them through a dense N × N gradient: 28 MiB on Cora, 1.4 GiB on PubMed, and 107 GiB on ogbn-arxiv (native PyTorch CSR). The docstring therefore recommends `edge_index` or `SparseTensor` inputs for large graphs. With `edge_index`, training on ogbn-arxiv takes 5.4–9.5 GiB on a V100. On Cora (one training step at T = 8 and 32), native PyTorch CSR input uses 15–25% less GPU memory than `edge_index` but is about 2x slower on the GPU and 3.5x slower on one CPU thread. The `SparseTensor` path (`--sparse-backend torch_sparse` in the example) has not been benchmarked.
* **Explainability.** `explain=True` is not supported (see Integration).
* **Step size with `normalize_over="source"`.** A node's coefficients can then sum to much more than one (up to 34.8 on Cora), and fixed-step solvers need much smaller steps: at T = 8, Euler trains only with step size 0.1. The docstring warns about this.
* **Differentiability.** With `mean_field=True`, the magnitude `r_i = |Σ_j a_ij exp(i x_j)|` is not differentiable where the sum vanishes. This implementation backpropagates the subgradient zero there, while the official code's square root gives NaN gradients. The default coupling is smooth everywhere.
* **Not ported.** The official settings listed above under "Not implemented".

## Checklist

* [x] Rerun the tests (GPU, `torch_sparse`), `pre-commit`, strict `mypy`, the documentation build and both examples outside CI on the final commit `328874e26`; see Tests and checks.
* [ ] Run the rest of the full PyG test suite (the part that finished on `25e47d72c` showed no regressions).
* [x] Add the PR number to the `CHANGELOG.md` entry (`0ce779764`).
* [x] Read the Docs and pre-commit.ci on the first commit of the PR.
* [ ] PyG's GitHub Actions workflows on the PR (awaiting approval to run).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
