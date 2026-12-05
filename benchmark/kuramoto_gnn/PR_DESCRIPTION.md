# Draft PR description (not opened yet)

Title: `Add KuramotoConv and KuramotoGNN to torch_geometric.contrib`

Paste everything below the line into the PR body, then add the PR number to the `CHANGELOG.md` entry.

---

## Summary

This PR adds the Kuramoto oscillator operator and model from [From Coupled Oscillators to Graph Neural Networks: Reducing Over-smoothing via a Kuramoto Model-based Approach](https://arxiv.org/abs/2311.03260) (Nguyen et al., AISTATS 2024) to `torch_geometric.contrib`:

* `torch_geometric.contrib.nn.conv.KuramotoConv`: integrates
  `dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)` from `X(0)` to `X(T)` and returns `X(T)`.
* `torch_geometric.contrib.nn.models.KuramotoGNN`: a linear encoder, one `KuramotoConv` and a linear decoder, as in the paper.
* `examples/contrib/kuramoto_gnn.py`: Cora or another Planetoid dataset, with `edge_index` or sparse input (`--sparse`).
* Tests in `test/contrib/nn/conv/test_kuramoto_conv.py` and `test/contrib/nn/models/test_kuramoto_gnn.py`, plus entries in `docs/source/modules/contrib.rst`, `examples/contrib/README.md` and `CHANGELOG.md`.

KuramotoGNN treats node features as the phases of coupled oscillators.
With natural frequencies `Ω = X(0)`, nodes can synchronize in frequency instead of collapsing to a common phase, which is the paper's argument for reduced over-smoothing at long integration times.
In our experiments on Cora (linked below), learned natural frequencies preserve classification accuracy at long integration times. The measurements do not isolate over-smoothing as the cause of the accuracy decline of equal-frequency controls, though, and the trained dynamics do not reach frequency synchronization within the measured interval (T = 16).

## API

```python
from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.contrib.nn.models import KuramotoGNN

conv = KuramotoConv(64, coupling=1.0, time=8.0, method='rk4', step_size=1.0,
                    heads=8)
out = conv(x, edge_index)               # x: [num_nodes, 64] -> [num_nodes, 64]
out = conv(x, edge_index, edge_weight)  # given weights replace attention
out = conv(x, adj_t)                    # torch.sparse or SparseTensor input
out = conv(x, edge_index, omega=omega)  # custom natural frequencies

model = KuramotoGNN(dataset.num_features, 64, dataset.num_classes, time=8.0,
                    input_dropout=0.5, dropout=0.5, heads=8)
logits = model(data.x, data.edge_index)
```

Conventions, all stated in the docstrings:

* **Shapes.** Node features and natural frequencies are `[num_nodes, F]`; the output has the same shape as the input. `edge_index` is `[2, num_edges]`, `edge_weight` is `[num_edges]`.
* **Direction.** With the default `flow="source_to_target"`, node `i` is coupled to the sources `j` of edges `(j, i)`, so messages flow from `edge_index[0]` to `edge_index[1]`.
* **Sparse layout.** Sparse inputs use PyG's transposed layout: entry `(i, j)` holds the coupling of node `i` to node `j`, as returned by `ToSparseTensor`. For sparse inputs, each evaluation of the vector field is a single sparse–dense product `A [sin X ‖ cos X]`, using `sin(x_j − x_i) = sin x_j cos x_i − cos x_j sin x_i`, so no per-edge messages are materialized at each solver stage.
* **Coupling coefficients.**
  * By default, `a_ij` is scaled dot-product attention, computed once from `X(0)`, normalized per target node, and averaged over heads.
  * Given `edge_weight` replaces attention. With `attention=False`, edge weights (or ones) are always used, which is the classical Kuramoto model on a weighted graph.
  * For sparse inputs, the matrix values are the edge weights and require `attention=False`. With `attention=True`, sparse values are ignored.
* **Solvers.**
  * `euler` and `rk4` (the 3/8 rule, matching `torchdiffeq`) are built in. The last step is shortened to end exactly at `time`.
  * Any other method (e.g. `dopri5`, as in the paper), and `adjoint=True`, go through `torchdiffeq.odeint` or `odeint_adjoint`, with `solver_kwargs` passed through.

Options for the official implementation's settings: `mean_field`, `detach_omega`, `normalization="squareplus"`, `normalize_over="source"`, and `clamp` (on `KuramotoGNN`).

## Dependencies

No new required dependencies.

* `torchdiffeq` is optional. It is imported only for methods other than `euler` and `rk4`, and for `adjoint=True`, with a clear error if it is missing. The default `rk4` path and the example's default settings run without it.
* `torch_sparse` is optional, as everywhere in PyG. `SparseTensor` inputs are supported when it is installed, and the tests cover that path when `WITH_TORCH_SPARSE` is true.

## Paper equation vs. official implementation

The official code ([Fsoft-AIC/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach](https://github.com/Fsoft-AIC/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach)) differs from the paper's equation in five settings:

* it uses a mean-field form of the coupling, which uses the averaged phase in place of the argument of the order parameter. The paper's appendix presents this form as a rewriting of the equation, but with the averaged phase it matches the equation only when neighboring phases are close;
* it detaches Ω;
* it clamps `X(0)` to `[0, π]`;
* on Cora, it uses squareplus attention normalized over source nodes.

The layer defaults follow the paper's equation. Each official setting is available as an option and documented in the class docstring, so both can be used.

## Validation

* **Unit tests (20 test functions, parametrized).**
  * They check against a dense reference implementation of the equation, for both solvers, both couplings, both normalizations and both directions.
  * They check that `edge_index`, `edge_weight`, `torch.sparse` and `SparseTensor` inputs agree, including gradients with respect to the sparse values.
  * They cover directed graphs, the uncoupled case (`dx/dt = ω`), frequency synchronization, shortening of the last step, invalid arguments and sparse size mismatches.
  * They also cover `torchdiffeq` fixed-step and adaptive solvers, the adjoint (also on edgeless graphs), and `torch.compile`.
* **Against the official code** (shared weights, eval mode, `dopri5`, the official Cora configuration):
  * logits agree to 1.5e-5 (maximum absolute value 6.3);
  * gradients of the training loss agree to 1e-8;
  * both take exactly 578 ODE function evaluations.
* **Training against the official code** (same 10 random splits, initializations and dropout masks, official training loop):
  * official 80.56 ± 1.50 vs. this PR with the official options 80.54 ± 1.49;
  * per-split differences of 0.10 points on average (at most 0.31);
  * with the paper equation, 81.61 ± 1.58.
* **Example.**
  * On a CUDA GPU (A30 MIG slice): 82.6% test accuracy on Cora with `edge_index` (0.039 s/epoch), 81.9% with `--sparse`.
  * On CPU, KuramotoGNN gets 81.4 ± 0.6 on the public split over 3 seeds, vs. 82.4 ± 0.8 for the 2-layer GCN under the same protocol.
* **CI's checks, run in our environment** on the head commit, with Python 3.14 and PyTorch 2.10 (details in EXPERIMENTS, linked below). PyG's own CI has not run on this PR yet:
  * `pytest` with `FULL_TEST=1`: 45 passed, without and with `torch_sparse` (built from source);
  * `pre-commit run --files <PR files>` with the hooks of `.pre-commit-config.yaml`: all hooks passed, no file changed;
  * strict `mypy` on the two new modules: no issues (see below);
  * `mypy` as in `linting.yml`: the same 9 errors as the base commit, all in modules this PR does not touch (6 unused `type: ignore` comments and 3 errors that depend on the environment);
  * the documentation build with `-W --keep-going`: both classes are rendered in `modules/contrib.html`, and the build reports the same 14 warnings as the base commit, none in the PR's files. They come from our environment, which cannot reproduce CI's: CI's Sphinx 5.1.1 does not run on Python 3.13 and later, so we used Sphinx 9.2.0; `nbsphinx` needs `pyzmq`, which has no wheel for our platform, so a stand-in registers only its configuration value, which leaves the tutorials' `nbgallery` directive unknown (4 errors) and the 8 tutorials it lists outside any toctree (8 warnings); and the build ran in parallel (`-j 4`, 2 warnings). A warning-free build has to be confirmed by CI.
* **Sparse inputs in float64 on Cora** (`SparseTensor` and `torch.sparse` CSR vs. `edge_index`, logits and gradients):
  * *Supported setting, stable step size.* With the default attention, whose coefficients sum to one for each node, and RK4 with step size 1, all sparse inputs agree with `edge_index` to 6e-17, and 50 epochs of training reach the same accuracy (81.5%) with both. The unit tests check this agreement in the same regime (normalization over target nodes, step sizes 0.1 to 0.5).
  * *Deliberately ill-conditioned stress cases.* With coefficient sums far above one (attention normalized over source nodes, up to 34.8 per node, or random edge weights, up to 87.6) and the same coarse step size 1, the inputs differ by 2e-9 to 2e-6. These differences are not an error of the sparse path: a single evaluation of the vector field agrees to 2e-15, `edge_index` inputs alone change as much under a 1e-15 relative perturbation of the input, and with step size 0.02 all inputs agree to 7e-16 again.

Strict `mypy` (PyG's settings without the override that skips `contrib`, including `warn_unused_ignores`) reports no issues in the two new modules, with and without `torch_sparse` installed. The modules annotate `**kwargs` and `reset_parameters` and narrow sparse inputs with `isinstance`. Three targeted `# type: ignore[override]` comments remain, on `edge_update`, `message` and `message_and_aggregate`: `MessagePassing` collects the arguments of these hooks from their signatures, so their signatures differ from the base class by design, as in every `MessagePassing` layer. A comment above them says so.

The benchmark and experiment scripts behind these numbers, with raw logs, are on a separate branch and are not part of this PR: [kuramoto-gnn-comparison/benchmark/kuramoto_gnn](https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn) ([README](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/README.md), [EXPERIMENTS](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md)).

## Limitations

* **Memory.** Direct backpropagation stores every solver stage, so memory grows linearly with `time / step_size` (240 MiB at T = 8 to 1.3 GiB at T = 64 on Cora). `adjoint=True` keeps memory constant (126 MiB) at about 35% more time per step.
* **Sparse inputs.** The `torch.sparse` path uses 15–25% less GPU memory on Cora. It is about 2x slower on GPU and 3.5x slower on CPU than `edge_index`. With attention (the default), the backward pass of `torch.sparse.mm` (PyTorch 2.10) forms the gradient w.r.t. the coupling coefficients as a dense N × N matrix: 29 MB on Cora, 1.5 GB on PubMed, and 107 GiB on ogbn-arxiv. The docstring therefore recommends `edge_index` or `SparseTensor` inputs for large graphs; with `edge_index`, training on ogbn-arxiv needs 5.4–9.5 GiB.
* **Step size with `normalize_over="source"`.** A node's coupling coefficients can then sum to much more than one (up to 34.8 on Cora), and fixed-step solvers need much smaller steps: on Cora at T = 8, Euler trains only with step size 0.1. The docstring warns about this.
* **Differentiability.** `mean_field=True` is not differentiable where `Σ_j a_ij exp(i x_j)` vanishes, as in the official code.
* **Not ported.** The official code also has cosine and Pearson attention variants, and initializes the query and key weights to 1e-5; the PR doesn't implement these. The docstring mentions the initialization.

## Checklist

* [x] Tests, `pre-commit`, `mypy` and the documentation build run on the head commit outside CI (see Validation).
* [ ] Add the PR number to the `CHANGELOG.md` entry once the PR is open.
* [ ] PyG's CI on the PR: its test jobs run only in `pyg-team/pytorch_geometric`, so they start once the PR is opened there.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
