# PR description

Opened as [pyg-team/pytorch_geometric#10957](https://github.com/pyg-team/pytorch_geometric/pull/10957), titled "Add `KuramotoConv` and `KuramotoGNN` to `torch_geometric.contrib`". Everything below the line is the PR body as opened, kept in sync with it. Do not link the blog before it is published.
Submission manifest: see [`SUBMISSION.md`](SUBMISSION.md) for the submitted revisions, validation checks, and experiment applicability.

---

## Summary

This PR adds the Kuramoto oscillator operator and model from [From Coupled Oscillators to Graph Neural Networks: Reducing Over-smoothing via a Kuramoto Model-based Approach](https://arxiv.org/abs/2311.03260) (Nguyen et al., AISTATS 2024) to `torch_geometric.contrib`. The model treats node features as the phases of coupled oscillators with natural frequencies `Ω = X(0)`. The paper argues that this lets nodes synchronize in frequency instead of collapsing to a common phase, which reduces over-smoothing at long integration times.

* `torch_geometric.contrib.nn.conv.KuramotoConv`, a `MessagePassing` layer that integrates
  `dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)` from `X(0)` to `X(T)` and returns `X(T)`.
* `torch_geometric.contrib.nn.models.KuramotoGNN`: a linear encoder, one `KuramotoConv`, an activation (ReLU by default), and a linear decoder, as in the paper.
* `examples/contrib/kuramoto_gnn.py`: node classification on Cora or another Planetoid dataset, with `edge_index` or sparse input (`--sparse`).
* Tests in `test/contrib/nn/conv/test_kuramoto_conv.py` and `test/contrib/nn/models/test_kuramoto_gnn.py`, entries in `examples/contrib/README.md` and `CHANGELOG.md`, and `edge_update` added to the excluded members in `docs/source/modules/contrib.rst` (the classes are documented through its existing `automodule` entries).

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

conv = KuramotoConv(64, attention=False)  # the classical Kuramoto model
out = conv(x, edge_index, edge_weight)    # coupling coefficients a_ij

model = KuramotoGNN(dataset.num_features, 64, dataset.num_classes, time=8.0,
                    input_dropout=0.5, dropout=0.5, heads=8)
logits = model(data.x, data.edge_index)  # [num_nodes, num_classes]
```

`KuramotoGNN` forwards every argument it does not use itself (e.g. `heads`, `method`, `adjoint`) to `KuramotoConv`, and accepts `in_channels=-1` for lazy initialization. Its `forward(x, edge_index, edge_weight=None, batch=None)` passes `edge_weight` and `batch` to the layer.

## Integration with PyG

* `KuramotoConv` subclasses `MessagePassing` (`aggr='add'`, `node_dim=0`; other values raise a `ValueError`) and follows its conventions. With the default `flow="source_to_target"`, node `i` is coupled to the sources `j` of edges `(j, i)`, i.e. messages flow from `edge_index[0]` to `edge_index[1]`. Sparse inputs use PyG's transposed layout, as returned by `ToSparseTensor`: entry `(i, j)` holds the coupling of node `i` to node `j`.
* **Attention.** The coefficients `a_ij` are computed once per forward pass, from `X(0)`, through the `edge_updater` / `edge_update` hook and `torch_geometric.utils.softmax` (normalized over each target's incoming edges and averaged over heads), and reused at every solver stage.
* **Coupling.** For `edge_index` inputs, `propagate` calls `message`, which computes `a_ij sin(x_j − x_i)` per edge. For sparse inputs, `message_and_aggregate` uses `sin(x_j − x_i) = sin x_j cos x_i − cos x_j sin x_i` to compute the coupling with a single `torch_geometric.utils.spmm` of `A` with `[sin X ‖ cos X]`, followed by elementwise operations, so no per-edge messages are materialized at each solver stage.
* **Utilities.** Self-loops come from `add_remaining_self_loops`. `torch.sparse` inputs are converted with `to_edge_index` and re-sorted into CSR order once per forward pass with `index_sort` and `index2ptr`. The linear layers are `torch_geometric.nn.dense.linear.Linear`, and the activation comes from `activation_resolver`.
* **Gradients.** By default, gradients flow to `X(0)` through all three of its roles: initial state, natural frequencies, and attention. With `adjoint=True`, the natural frequencies enter the vector field as a view (`omega.view_as(omega)`), so that `odeint_adjoint` does not count the path through the attention twice. A test checks adjoint against ordinary gradients.

## Supported inputs and solvers

* **Graphs:** `edge_index` (also as `EdgeIndex`) with optional `edge_weight`; `torch.sparse` COO, CSR and CSC matrices; and `torch_sparse.SparseTensor` when `torch_sparse` is installed. For sparse matrices, the values are the edge weights.
* **Coupling coefficients:** scaled dot-product attention (default), or, with `attention=False`, the edge weights or ones (the classical Kuramoto model on a weighted graph). Edge weights are used only with `attention=False` and are cast to the dtype of `x`. With `attention=True`, passing `edge_weight` raises a `ValueError` and the values of a sparse matrix are ignored; passing `edge_weight` together with a sparse matrix always raises one.
* **Mini-batches:** `forward` takes an optional `batch` vector, which only matters for `normalization="squareplus"`. Squareplus is not shift-invariant, and, as in the official code, the scores are shifted by their global maximum, so that without `batch` the coefficients of one graph depend on the other graphs of a mini-batch. With `batch`, each graph's scores are shifted by its own maximum, and each graph gets the coefficients it gets alone. Softmax attention normalizes each node's edges separately and does not need `batch`.
* **Natural frequencies:** `Ω = X(0)` by default, or any tensor of the same shape via `omega`.
* **Solvers:** built-in `euler` and `rk4` (the 3/8 rule, matching `torchdiffeq`'s `rk4`), whose last step is shortened to end exactly at `time`, and which work with `torch.compile`. Any other `torchdiffeq` method (e.g. the paper's `dopri5`) and `adjoint=True` go through `torchdiffeq.odeint` / `odeint_adjoint`, with `solver_kwargs` passed through. `torchdiffeq` is optional and imported only then, with a clear error if it is missing.

## Paper equation vs. official implementation

The layer defaults follow the paper's equation. The official code ([Fsoft-AIC/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach](https://github.com/Fsoft-AIC/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach)) differs in five settings, each available as an opt-in option and documented in the docstrings:

| Option | Official behavior |
| --- | --- |
| `mean_field=True` | mean-field coupling `r_i sin(φ_i − x_i)` with the averaged phase `φ_i = Σ_j a_ij x_j`, which matches the equation only when neighboring phases are close |
| `normalization="squareplus"` | squareplus instead of softmax attention (Cora), with the scores shifted by their global maximum (by each graph's maximum if `batch` is given) |
| `normalize_over="source"` | attention normalized over each source node's outgoing edges (Cora) |
| `detach_omega=True` | no gradient through `Ω` |
| `clamp=True` (`KuramotoGNN`) | `X(0)` clamped to `[0, π]` |

Exact agreement with the official code also requires two steps outside the layer: initializing the query and key weights to `1e-5` (mentioned in the docstring), and passing `edge_index.flip(0)` on directed graphs, since the official code aggregates into `edge_index[0]`.

**Not implemented:** cosine and Pearson attention (the official PubMed and Amazon Photo settings), batch normalization after the encoder and test-time early stopping of the integration (ogbn-arxiv), and the official guard that aborts after 10,000 evaluations of the vector field.

## Tests and checks

**Unit tests** (29 test functions, parametrized):
* agreement with a dense reference implementation of the equation, for both built-in solvers, both couplings, both normalizations, and both normalization directions;
* agreement of `edge_index`, `edge_weight`, `torch.sparse`, `EdgeIndex`, and `SparseTensor` inputs, including gradients with respect to the sparse values, and the casts of edge weights and sparse values to the dtype of `x`;
* squareplus attention, `KuramotoConv` and `KuramotoGNN` on a batch of two graphs against each graph alone, for both normalization directions, and squareplus for scores far below the maximum;
* directed graphs, the uncoupled case (`dx/dt = ω`), frequency synchronization of strongly coupled oscillators, shortening of the last step, invalid arguments (including a non-finite `time` or `step_size`, `edge_weight` with attention, and a `batch` of the wrong shape), and sparse size mismatches;
* the built-in solvers against `torchdiffeq`'s fixed-step solvers, adaptive solvers, adjoint against ordinary gradients, the adjoint on edgeless graphs, and `torch.compile`;
* `KuramotoGNN`, including clamping, edge weights, and lazy initialization.

The four tests that use `torchdiffeq` (fixed-step and adaptive solvers, and both adjoint tests) are marked `@withPackage('torchdiffeq')`. No CI configuration or requirements file of PyG installs `torchdiffeq`, so CI will skip them; they passed in the checks below.

**Agreement with the official code.** This was tested in one configuration only: Cora, the official options, T = 8, K = 0.9, and `dopri5`. The environment was adapted: the official code targets PyTorch 1.8.1 and PyG 1.7, and we ran it on PyTorch 2.14.1 (a 9-epoch check also on PyTorch 2.10) with the three `torch_sparse` / `torch_scatter` functions it calls replaced by PyG equivalents.
* With shared weights in eval mode, logits agree to 1.5e-5 (maximum absolute value 6.3), gradients of the training loss agree to 1e-8, and both take exactly 578 ODE function evaluations.
* Trained on the same 10 random splits, with the same initializations and dropout masks, the official code reaches 80.56 ± 1.50% and this PR with the official options 80.54 ± 1.49% (mean ± population std over the splits). Per-split differences are 0.10 points on average and at most 0.30 points (3 of 985 test nodes). With the paper equation, this PR reaches 81.61 ± 1.58%.

**Completed outside CI** (Python 3.14.2, PyTorch 2.10.0, `torchdiffeq` installed, a CPU node with 4 threads) on `8145167d1` (the only later commit, `0ce779764`, adds this PR's number to `CHANGELOG.md`); the logs are in [`validate/`](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_S/validate) and [`validate3/`](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_S/validate3):
* `pytest` with `FULL_TEST=1`: 60 passed, without and with `torch_sparse` (0.6.18);
* `pre-commit run --files <PR files>` with the hooks of `.pre-commit-config.yaml`: all hooks passed and no file changed;
* strict `mypy` on the two new modules: no issues, with and without `torch_sparse`. Three targeted `# type: ignore[override]` comments remain on `edge_update`, `message` and `message_and_aggregate`, whose signatures differ from the base class by design, since `MessagePassing` collects their arguments from them;
* `mypy` as in `linting.yml`: the same 9 errors as on the base commit, none in the PR's files;
* documentation build with `-W --keep-going`: both classes render in `modules/contrib.html`; the same 10 warnings as on the base commit in our environment, none in the PR's files;
* `SparseTensor` and `torch.sparse` CSR against `edge_index` on Cora in float64: logits agree to 6e-17 and gradients to 3e-16 (relative) with the default attention, and 50 epochs of training in float32 reach the same accuracy (81.5%) with `SparseTensor` and `edge_index` inputs. With `normalize_over="source"` (coefficient sums up to 34.8) or random edge weights (up to 87.6), RK4 at step size 1 is ill-conditioned: sparse and `edge_index` outputs differ by up to 2e-9 and 2e-6, as much as the `edge_index` output itself changes when the input is perturbed by a relative 1e-15. With one Euler step, or RK4 at step size 0.02, all differences are below 3e-15;
* the example on CPU, with and without `--sparse` (and on a GPU at an earlier commit).

**Upstream CI.** On this PR, the Read the Docs build and pre-commit.ci passed. The GitHub Actions workflows (Testing, Linting, Documentation, Changelog Enforcer, PR Labeler) are waiting for a maintainer to approve runs from a first-time contributor; the tests will skip the `torchdiffeq` tests there (see above).

## Experimental findings

On the Planetoid public splits (3 seeds), KuramotoGNN keeps its accuracy at long integration times on Cora and PubMed. At T = 64, it reaches 80.9% on Cora and 78.9% on PubMed, while controls with zero natural frequencies (`Ω = 0`, with sine or with linear diffusion coupling) fall to 74–75% and 72%. On CiteSeer, the controls hold their accuracy too. Setting `Ω = 0` removes both the differences between the nodes' frequencies and the input-dependent driving term `Ω = X(0)`, so the controls do not isolate the effect of distinct frequencies. GCNII with 64 layers matches or beats KuramotoGNN at its best T on all three datasets. In our measurements, the controls do not get smoother beyond T = 8 as they lose accuracy, and the trained dynamics do not frequency-synchronize within T = 16, so the results do not isolate the paper's proposed mechanism. Neither this PR nor the official code reached the paper's reported Cora accuracy in our runs (81.39% and 81.26% against 85.18% at T = 12, K = 1).

A second, controlled study on the final commit ([protocol](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/study/PROTOCOL.md), fixed before tuning; [results](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_S)) compared KuramotoGNN (K = 1, T = 4 to 32) with an MLP, GCNs of 2 to 16 layers, and the same module with zero coupling, all of hidden width 64 with a shared linear classifier and tuned on validation data with the same budget, over 10 seeds on Cora (homophilous) and Actor (heterophilous). On Cora, KuramotoGNN reached 80.9–82.0%, against 80.2% for the best of these GCNs (2 layers; 31.0% at 16 layers), 59.7% for the MLP, and 56.5–57.8% without coupling; its paired advantage over the 2-layer GCN was 0.6 to 1.8 points depending on T (the 95% interval at T = 4 includes zero). On Actor, KuramotoGNN (32.6–34.4%) was more accurate than every GCN (25.2–30.6%) but 1.5 to 2.5 points less accurate than the same module without coupling (35.2–35.9%), and below the MLP (36.2%). The GCNs are matched in width and tuning budget, not the tuned baselines of the literature, and the study covers two datasets.

The scripts, per-seed results, and raw logs are on a separate branch and are not part of this PR: [kuramoto-gnn-comparison/benchmark/kuramoto_gnn](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn) ([README](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/README.md), [EXPERIMENTS](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md), which also lists the code version of every experiment and the validation runs of earlier commits).

## Known limitations

* **Memory.** Direct backpropagation stores every solver stage, so memory grows linearly with `time / step_size`: on Cora (RK4, step size 1, CSR input, an A30 MIG slice), one training step peaks at 240 MiB at T = 8 and 1.3 GiB at T = 64. `adjoint=True` keeps it at 126 MiB, at about 35% more time per step.
* **Sparse inputs on large graphs.** With attention, PyTorch (2.10) backpropagates to the values of a `torch.sparse` matrix through a dense N × N gradient: 28 MiB on Cora, 1.4 GiB on PubMed, and 107 GiB on ogbn-arxiv. The docstring therefore recommends `edge_index` or `SparseTensor` inputs for large graphs. With `edge_index`, training on ogbn-arxiv takes 5.4–9.5 GiB on a V100. On Cora (one training step at T = 8 and 32), the `torch.sparse` path uses 15–25% less GPU memory than `edge_index` but is about 2x slower on the GPU and 3.5x slower on one CPU thread.
* **Step size with `normalize_over="source"`.** A node's coefficients can then sum to much more than one (up to 34.8 on Cora), and fixed-step solvers need much smaller steps: at T = 8, Euler trains only with step size 0.1. The docstring warns about this.
* **Differentiability.** With `mean_field=True`, the magnitude `r_i = |Σ_j a_ij exp(i x_j)|` is not differentiable where the sum vanishes. This implementation backpropagates the subgradient zero there, while the official code's square root gives NaN gradients. The default coupling is smooth everywhere.
* **Not ported.** The official settings listed above under "Not implemented".

## Checklist

* [x] Rerun the tests, `pre-commit`, `mypy`, and the documentation build outside CI on `8145167d1`, the head before the CHANGELOG-only commit (see Tests and checks).
* [x] Add the PR number to the `CHANGELOG.md` entry (`0ce779764`).
* [x] Read the Docs and pre-commit.ci on the PR.
* [ ] PyG's GitHub Actions workflows on the PR (awaiting approval to run).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
