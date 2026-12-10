# PR description

Opened as [pyg-team/pytorch_geometric#10957](https://github.com/pyg-team/pytorch_geometric/pull/10957), titled "Add `KuramotoConv` and `KuramotoGNN` to `torch_geometric.contrib`". Everything below the line is the PR body for the final commit `892293071`, as posted on the PR on 2026-12-10. Do not link the blog before it is published.
Submission manifest: see [`SUBMISSION.md`](SUBMISSION.md) for the submitted revisions, validation checks, and experiment applicability.

---

## Summary

This PR implements [KuramotoGNN (Nguyen et al., AISTATS 2024)](https://arxiv.org/abs/2311.03260) in `torch_geometric.contrib`. Nodes evolve via `dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)`. The paper motivates this rule through frequency synchronization: nodes can move at the same speed while keeping different phases. This PR adds:

- `KuramotoConv` (`torch_geometric.contrib.nn.conv`): integrates `X(0)` to `X(T)` with learned attention or prescribed `omega`/`edge_weight`.
- `KuramotoGNN` (`torch_geometric.contrib.nn.models`): input dropout, linear encoder, optional clamping, `KuramotoConv`, activation (ReLU by default), dropout, and linear decoder.
- Two examples (`examples/contrib/kuramoto_gnn.py`, `examples/contrib/kuramoto_oscillators.py`), tests (`test/contrib/nn/conv/test_kuramoto_conv.py`, `test/contrib/nn/models/test_kuramoto_gnn.py`), exports, docs, changelog, and `.github/workflows/testing_kuramoto.yml`.

Built-in Euler and RK4 need no extra dependencies; adaptive solvers and adjoint differentiation use optional `torchdiffeq`.

## Usage

Until this PR is merged, install its branch into an environment with PyTorch (this replaces an installed `torch_geometric`); add `pip install torchdiffeq` for adaptive solvers and `adjoint=True`:

```bash
pip install "git+https://github.com/SydneyBlu/kuramoto-gnn.git@kuramoto-gnn"
```

The layer can be used without downloading a dataset or installing `torchdiffeq`:

```python
import torch
from torch_geometric.contrib.nn.conv import KuramotoConv

x = torch.randn(4, 8)
edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
conv = KuramotoConv(8, time=4.0, heads=2)
out = conv(x, edge_index)
print(out.shape)  # torch.Size([4, 8])

# Prescribed natural frequencies (by default, omega = x):
omega = torch.randn_like(x)
out = conv(x, edge_index, omega=omega)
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

Start with `coupling=1.0`, `time=4–8`, and RK4 (`step_size=1.0`), checking sensitivity to a smaller step. Set `attention=False` for prescribed `edge_weight`.

To train the classifier on Cora, run the first command below. The script restores the weights with the best validation accuracy before its final evaluation. The second command runs the oscillator example (coupling regimes and an inverse problem):

```bash
python examples/contrib/kuramoto_gnn.py --dataset Cora --seed 0
python examples/contrib/kuramoto_oscillators.py
```

The classifier's docstring covers its other options: `--dataset CiteSeer` or `PubMed`, `--method dopri5` and `--adjoint` (both need `torchdiffeq`), `--sparse` or `--sparse-backend torch_sparse`, and `--checkpoint model.pt`, which saves the weights with the constructor arguments. To reload such a checkpoint for evaluation:

```python
checkpoint = torch.load('model.pt', map_location='cpu')
model = KuramotoGNN(**checkpoint['model_kwargs'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()  # Disable dropout.
```

## Implementation

- **`MessagePassing` hooks:** Default `source_to_target` flow (`edge_index[0]` to `edge_index[1]`). `edge_update` computes multi-head attention once from `X(0)` (incoming-normalized, head-averaged); `message` evaluates weighted sine differences per solver stage.
- **Sparse inputs:** COO, CSR, CSC, and `SparseTensor` use PyG's transposed layout (`adj_t[i, j]` is `j -> i`). Since `sin(x_j - x_i) = sin(x_j) cos(x_i) - cos(x_j) sin(x_i)`, `message_and_aggregate` computes the coupling with one sparse product against `[sin X | cos X]` instead of per-edge tensors.
- **Built-in solvers:** `"euler"` and `"rk4"` (3/8 rule) keep `torchdiffeq` optional.
- **Adjoint gradients:** Adjoint differentiation keeps the gradients through the initial states, the frequencies and the attention weights; attention is not counted twice when `omega` defaults to `x`.
- **Edge handling and validation:** Duplicate edges merge the same way for every input format (into one edge with attention; prescribed weights are cast to `x.dtype` and summed). Existing self-loops are kept, and `add_self_loops=True` adds missing ones. `batch` keeps squareplus shifts per graph. Shapes, indices, solver options, and `MessagePassing` settings are validated upfront.

## Paper equation vs. released code

The defaults implement the paper's equation. Five optional settings match the released code's Cora configuration:

| Setting | Released-code behavior |
|---|---|
| `mean_field=True` | Mean-field rule `r_i sin(φ_i − x_i)` with `φ_i = Σ_j a_ij x_j`; equals pairwise coupling only for nearby phases and unit row sums |
| `normalization="squareplus"` | Squareplus attention normalization |
| `normalize_over="source"` | Normalize attention over each source node's outgoing edges |
| `detach_omega=True` | No gradient through the natural frequencies |
| `clamp=True` (`KuramotoGNN`) | Clamp `X(0)` to `[0, π]` |

That configuration also initializes the query/key weights to `1e-5` and reverses edges on directed graphs; the `KuramotoGNN` docstring gives the complete recipe. We compared it with the released code on Cora only. Other released configurations are not fully supported: cosine/Pearson attention, encoder batch norm, test-time early stopping, and the evaluation-count guard are not implemented.

## Validation

On `892293071` (`8922930719b861097649ec534ab2bbc3fed58532`), Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5:

| Environment | Kuramoto test results (on `892293071`) |
|---|---|
| A30 MIG GPU, `FULL_TEST=1`, without torch_sparse | 239 passed; 12 SparseTensor cases skipped |
| CPU, without torch_sparse | 216 passed; 12 SparseTensor cases skipped |
| CPU, torch_sparse 0.6.18 installed | 228 passed |

76 parametrized test functions cover dense references, sparse layouts, gradients (states, frequencies, weights, attention, direct vs. adjoint), analytic uncoupled Jacobians, Euler/RK4 convergence, permutation/edge-order invariance, batching, duplicates, invalid inputs, reduced precision, autocast, and compiled backward (combined GPU and SparseTensor branch coverage on `892293071`: 99% for the layer, 100% for the model). Strict mypy (with and without `torch_sparse`), pre-commit hooks, Sphinx (no new warnings), PyG's mypy config (same 9 base errors, none in PR files), and both examples (sparse backends, restored weights, `--adjoint`, and reloading a `--checkpoint` as shown above, including a GPU checkpoint in a CPU-only process) passed on `892293071`. The Python snippets above run as written on this commit. The install command above, run verbatim in a fresh environment just before this commit was pushed, installed the branch's previous head `bf0110fdf` (which differs only in docstrings), and the snippets ran with it.

A broader PyG suite ran on the earlier `25e47d72c` and on base `ea2c5f62d`; both jobs reached their 135-minute limit at the same test: of 5,132 tests completed on both trees, none regressed and 3 failed on both for environmental reasons (partial earlier-revision coverage, not a full-suite pass). Logs and records are linked in [EXPERIMENTS.md](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md).

## Results and limitations

Historical results (10 runs, mean ± SD, `T = 8`, from `benchmark/kuramoto_gnn/results/sherlock_S/report/summary.md` on the fork's `kuramoto-gnn-comparison` branch, a separate study revision, not a current-head benchmark; GCN-2 is a two-layer GCN):

| Dataset | KuramotoGNN, K = 1 | GCN-2 | Uncoupled, K = 0 | MLP |
|---|---|---|---|---|
| Cora | 82.02 ± 0.43 | 80.24 ± 1.01 | 57.72 ± 1.01 | 59.70 ± 0.72 |
| Actor | 33.53 ± 1.05 | 30.57 ± 0.76 | 35.92 ± 1.35 | 36.16 ± 1.04 |

Coupling helps on Cora, where neighbors share labels, and hurts on Actor, where GCN-2 also trails the MLP. The accuracy has a cost: in the same study, a KuramotoGNN training step (RK4, step 1) took about 4.2 times as long as a GCN-2 step on Cora (23.3 vs. 5.6 ms on an RTX 2080 Ti) and 6.4 times as long on Actor. Historical experiments show useful long-horizon classification on Cora and PubMed, but not a general advantage over competitive GNNs. The trained Cora dynamics we inspected do not frequency-lock within T = 16, and zero-frequency ablations remove both frequency diversity and the persistent input drive, so they do not isolate the proposed mechanism. Our reruns also did not reach the paper's reported Cora accuracy.

Limitations:

- **Solver cost:** direct backpropagation stores solver stages. Adjoint mode reduces that memory growth but adds computation. Fixed steps need step-size sensitivity checks, especially with `normalize_over="source"`.
- **Native sparse memory:** When sparse values require gradients, PyTorch 2.10 can form a dense `N × N` gradient; use `edge_index` or `SparseTensor` on large graphs (historical 15–25% memory savings and roughly 2× GPU slowdown apply to native CSR; `SparseTensor` speed is unbenchmarked).
- **Precision:** Reduced-precision tests cover edge lists with built-in RK4; use `float32` for adaptive/adjoint solvers, as sparse half-precision support varies.
- **Explainability and mean-field gradient:** `explain=True` is unsupported because preprocessing merges and reorders edges. In `mean_field=True`, magnitude is nondifferentiable at zero and uses a zero subgradient.

## CI note

`.github/workflows/testing_kuramoto.yml` runs the `torchdiffeq` and `torch_sparse` tests (`FULL_TEST=1`, rejecting missing-`torchdiffeq` skips) and smoke-runs both examples. Upstream GitHub Actions still awaits maintainer approval. We are happy to fold it into an existing optional-dependency workflow if maintainers prefer.

## Additional information

CS224W course project; the blog post will be linked when available.
