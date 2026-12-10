# PR description

Opened as [pyg-team/pytorch_geometric#10957](https://github.com/pyg-team/pytorch_geometric/pull/10957), titled "Add `KuramotoConv` and `KuramotoGNN` to `torch_geometric.contrib`". Everything below the line is the PR body for the final commit `bf0110fdf`, as posted on the PR on 2026-12-10. Do not link the blog before it is published.
Submission manifest: see [`SUBMISSION.md`](SUBMISSION.md) for the submitted revisions, validation checks, and experiment applicability.

---

## Summary

This PR implements [KuramotoGNN (Nguyen et al., AISTATS 2024)](https://arxiv.org/abs/2311.03260) in `torch_geometric.contrib`. Nodes evolve via `dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)`. The paper motivates this rule through frequency synchronization: nodes can move at the same speed while keeping different phases. This PR adds:

- `KuramotoConv` (`torch_geometric.contrib.nn.conv`): integrates `X(0)` to `X(T)` with learned attention or prescribed `omega`/`edge_weight`.
- `KuramotoGNN` (`torch_geometric.contrib.nn.models`): input dropout, linear encoder, optional clamping, `KuramotoConv`, activation (ReLU by default), dropout, and linear decoder.
- Two examples (`examples/contrib/kuramoto_gnn.py`, `examples/contrib/kuramoto_oscillators.py`), tests (`test/contrib/nn/conv/test_kuramoto_conv.py`, `test/contrib/nn/models/test_kuramoto_gnn.py`), exports, docs, changelog, and `.github/workflows/testing_kuramoto.yml`.

Built-in Euler and RK4 need no extra dependencies; adaptive solvers and adjoint differentiation use optional `torchdiffeq`.

## Usage

Self-contained `KuramotoConv` example (no dataset or `torchdiffeq`):

```python
import torch
from torch_geometric.contrib.nn.conv import KuramotoConv

x = torch.randn(4, 8)
edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
conv = KuramotoConv(8, time=4.0, heads=2)
out = conv(x, edge_index)
print(out.shape)  # torch.Size([4, 8])
```

Node classification with `KuramotoGNN` using `Planetoid`:

```python
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.datasets import Planetoid

dataset = Planetoid(root='/tmp/Planetoid', name='Cora')
data = dataset[0]
model = KuramotoGNN(dataset.num_features, 64, dataset.num_classes,
                    time=8.0, heads=8)
logits = model(data.x, data.edge_index)  # [num_nodes, num_classes]
```

Start with `coupling=1.0`, `time=4–8`, and RK4 (`step_size=1.0`), checking sensitivity to a smaller step. Set `attention=False` for prescribed `edge_weight`, and pass keyword-only `omega` to set natural frequencies.

Example commands (the classifier restores best-validation weights before final evaluation and saving):

| Use case | Command | Notes |
|---|---|---|
| Cora (seeded) | `python examples/contrib/kuramoto_gnn.py --dataset Cora --seed 0` | Built-in RK4, no extra deps |
| Another Planetoid dataset | `python examples/contrib/kuramoto_gnn.py --dataset PubMed --seed 0` | `Cora`, `CiteSeer`, or `PubMed` |
| Adaptive solver | `python examples/contrib/kuramoto_gnn.py --method dopri5` | Requires `pip install torchdiffeq` |
| Adjoint differentiation | `python examples/contrib/kuramoto_gnn.py --adjoint` | Requires `pip install torchdiffeq` |
| Native PyTorch CSR | `python examples/contrib/kuramoto_gnn.py --sparse` | Same as `--sparse-backend torch` |
| `torch_sparse` input | `python examples/contrib/kuramoto_gnn.py --sparse-backend torch_sparse` | Requires `torch_sparse` |
| Save checkpoint | `python examples/contrib/kuramoto_gnn.py --checkpoint model.pt` | Saves `state_dict` and `model_kwargs` |
| Oscillator simulation | `python examples/contrib/kuramoto_oscillators.py` | Coupling regimes and inverse problem |

Reload a checkpoint with:

```python
checkpoint = torch.load('model.pt')
model = KuramotoGNN(**checkpoint['model_kwargs'])
model.load_state_dict(checkpoint['state_dict'])
```

## Implementation

- **`MessagePassing` hooks:** Default `source_to_target` flow (`edge_index[0]` to `edge_index[1]`). `edge_update` computes multi-head attention once from `X(0)` (incoming-normalized, head-averaged); `message` evaluates weighted sine differences per solver stage.
- **Sparse sine identity:** COO, CSR, CSC, and `SparseTensor` use PyG's transposed layout (`adj_t[i, j]` is `j -> i`). Via `sin(x_j - x_i) = sin(x_j) cos(x_i) - cos(x_j) sin(x_i)`, `message_and_aggregate` computes coupling with one sparse product against `[sin X | cos X]`, avoiding per-edge tensors per stage.
- **Built-in solvers:** `"euler"` and `"rk4"` (3/8 rule) are built in, keeping `torchdiffeq` optional.
- **Adjoint gradient paths:** `adjoint_params` passes `alpha` and a separate view of `omega` (omitting empty tensors), keeping all three gradient paths (`x`, `omega`, `alpha`) without double-counting attention when `omega` defaults to `x`.
- **Edge handling and validation:** Duplicates merge identically across formats before integration (one edge with attention; prescribed weights cast to `x.dtype` and summed). Existing self-loops are kept; `add_self_loops=True` adds missing ones. `batch` keeps squareplus shifts per-graph; shapes, indices, solver options, and `MessagePassing` settings are validated upfront.

## Paper equation vs. released code

Defaults match the paper equation. Five optional settings match the released Cora configuration: `mean_field=True` (`r_i sin(φ_i − x_i)`, `φ_i = Σ_j a_ij x_j`, matching pairwise coupling only for nearby phases and unit row sums), `normalization="squareplus"`, `normalize_over="source"`, `detach_omega=True`, and `clamp=True` on `KuramotoGNN` (clamping `X(0)` to `[0, π]`). That configuration also initializes query/key weights to `1e-5` and reverses edges on directed graphs; the full checked recipe is in the `KuramotoGNN` docstring, and compatibility is checked only for that setup. Cosine/Pearson attention, encoder batch norm, test-time early stopping, and the evaluation-count guard are not implemented.

## Validation

On `bf0110fdf` (`bf0110fdfe31721c5acedeca5c426f4f75321419`), Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5:

| Environment | Kuramoto test results (on `bf0110fdf`) |
|---|---|
| A30 MIG GPU, `FULL_TEST=1`, without torch_sparse | 239 passed; 12 SparseTensor cases skipped |
| CPU, without torch_sparse | 216 passed; 12 SparseTensor cases skipped |
| CPU, torch_sparse 0.6.18 installed | 228 passed |

76 parametrized test functions cover dense references, sparse layouts, gradients (states, frequencies, weights, attention, direct vs. adjoint), analytic uncoupled Jacobians, Euler/RK4 convergence, permutation/edge-order invariance, batching, duplicates, invalid inputs, reduced precision, autocast, and compiled backward (combined GPU and SparseTensor branch coverage on `bf0110fdf`: 99% for the layer, 100% for the model). Strict mypy (with and without `torch_sparse`), pre-commit hooks, Sphinx (no new warnings), PyG's mypy config (same 9 base errors, none in PR files), and both examples (sparse backends, restored weights, `--adjoint`, and reloading a `--checkpoint` as documented) passed on `bf0110fdf`.

A broader PyG suite ran on the earlier `25e47d72c` and on base `ea2c5f62d`; both jobs reached their 135-minute limit at the same test: of 5,132 tests completed on both trees, none regressed and 3 failed on both for environmental reasons (partial earlier-revision coverage, not a full-suite pass). Logs and records are linked in [EXPERIMENTS.md](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md).

## Results and limitations

Historical results (10 runs, mean ± SD, `T = 8`, from `benchmark/kuramoto_gnn/results/sherlock_S/report/summary.md` on the fork's `kuramoto-gnn-comparison` branch, a separate study revision, not a current-head benchmark):

| Dataset | KuramotoGNN, K = 1 | Uncoupled, K = 0 | MLP |
|---|---|---|---|
| Cora | 82.02 ± 0.43 | 57.72 ± 1.01 | 59.70 ± 0.72 |
| Actor | 33.53 ± 1.05 | 35.92 ± 1.35 | 36.16 ± 1.04 |

Coupling helps on Cora, where neighbors share labels, and hurts on Actor. Historical experiments show useful long-horizon classification on Cora and PubMed, but not a general advantage over competitive GNNs. The trained Cora dynamics we inspected do not frequency-lock within T = 16, and zero-frequency ablations remove both frequency diversity and the persistent input drive, so they do not isolate the proposed mechanism. Our reruns also did not reach the paper's reported Cora accuracy.

Limitations:

- **Solver cost:** direct backpropagation stores solver stages. Adjoint mode reduces that memory growth but adds computation. Fixed steps need step-size sensitivity checks, especially with `normalize_over="source"`.
- **Native sparse memory:** When sparse values require gradients, PyTorch 2.10 can form a dense `N × N` gradient; use `edge_index` or `SparseTensor` on large graphs (historical 15–25% memory savings and roughly 2× GPU slowdown apply to native CSR; `SparseTensor` speed is unbenchmarked).
- **Precision:** Reduced-precision tests cover edge lists with built-in RK4; use `float32` for adaptive/adjoint solvers, as sparse half-precision support varies.
- **Explainability and mean-field gradient:** `explain=True` is unsupported because preprocessing merges and reorders edges. In `mean_field=True`, magnitude is nondifferentiable at zero and uses a zero subgradient.

## CI note

`.github/workflows/testing_kuramoto.yml` runs the `torchdiffeq` and `torch_sparse` tests (`FULL_TEST=1`, rejecting missing-`torchdiffeq` skips) and smoke-runs both examples. Upstream GitHub Actions still awaits maintainer approval. We are happy to fold it into an existing optional-dependency workflow if maintainers prefer.

## Additional information

CS224W course project; the blog post will be linked when available.
