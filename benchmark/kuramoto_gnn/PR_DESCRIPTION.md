# PR description

Opened as [pyg-team/pytorch_geometric#10957](https://github.com/pyg-team/pytorch_geometric/pull/10957), titled "Add `KuramotoConv` and `KuramotoGNN` to `torch_geometric.contrib`". Everything below the line is the PR body for the final commit `529962bbc`, as posted on the PR on 2026-12-10. Do not link the blog before it is published.
Submission manifest: see [`SUBMISSION.md`](SUBMISSION.md) for the submitted revisions, validation checks, and experiment applicability.

---

## Summary

As GNNs get deeper, repeated neighborhood averaging can make node representations increasingly similar (over-smoothing). [KuramotoGNN (Nguyen et al., AISTATS 2024)](https://arxiv.org/abs/2311.03260) takes a different approach: it treats node features as coupled oscillators that evolve continuously in time,

`dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)`.

Each node has its own natural frequency `ω_i`, and the sine coupling pulls neighbors together. Oscillators with different natural frequencies can synchronize their *speeds* without converging to the same *phase*, which the paper uses to exchange information between neighbors while keeping their representations distinct.

![Toy simulation: with equal natural frequencies the phases converge to one trajectory; with distinct frequencies they rotate at a common speed but keep their phase offsets](https://raw.githubusercontent.com/SydneyBlu/kuramoto-gnn/blog-rewrite/blog/sync_regimes.png)

*Toy simulation of a 14-node graph, not a trained model: equal frequencies converge to one phase trajectory (over-smoothing); distinct frequencies share a speed and keep their offsets. Both outcomes depend on the [simulation settings](https://github.com/SydneyBlu/kuramoto-gnn/blob/blog-rewrite/blog/validation/make_sync_regimes.py).*

This PR adds two reusable components to `torch_geometric.contrib`:

- `KuramotoConv` (`torch_geometric.contrib.nn.conv`): a `MessagePassing` operator that integrates these dynamics from `X(0)` to `X(T)`. Coupling weights come from attention or are given as `edge_weight`, and natural frequencies default to the input (`omega = x`) or are given explicitly, so the layer also simulates the classical Kuramoto model.
- `KuramotoGNN` (`torch_geometric.contrib.nn.models`): an encoder–oscillator–decoder model for node-level prediction (input dropout, linear encoder, `KuramotoConv`, ReLU, dropout, linear decoder).

It also adds two runnable examples (node classification on Cora/CiteSeer/PubMed, and oscillator simulation with gradient-based recovery of a coupling strength), tests, exports, docs, a changelog entry and `.github/workflows/testing_kuramoto.yml`. The default path uses only PyTorch and PyG's message-passing utilities, with built-in Euler and RK4 solvers; adaptive solvers and adjoint differentiation use the optional `torchdiffeq`.

The paper's equation and the authors' released code differ in several respects. Our defaults follow the paper's equation, and five optional settings select the released code's variants for controlled comparisons ([below](#paper-equation-vs-released-code)).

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

| Argument | Meaning |
|---|---|
| `time` | How long nodes exchange information (continuous depth); start with 4–8 |
| `coupling` | How strongly nodes respond to their neighbors (`K`); start with 1 |
| `heads` | Attention heads that estimate the coupling weights |
| `method`, `step_size` | Solver and its resolution; built-in `"rk4"` with `step_size=1.0` by default; check sensitivity to a smaller step |
| `attention=False` | Use prescribed `edge_weight` instead of attention |
| `omega` (in `forward`) | Prescribed natural frequencies |

`mean_field`, `normalization="squareplus"`, `normalize_over="source"`, `detach_omega` and `clamp` only reproduce the released code; `adjoint` and `solver_kwargs` are further numerical controls.

The examples train the classifier on Cora (restoring the weights with the best validation accuracy before the final evaluation) and run the oscillator simulation:

```bash
python examples/contrib/kuramoto_gnn.py --dataset Cora --seed 0
python examples/contrib/kuramoto_oscillators.py
```

On `529962bbc`, they end with (the classifier on a CPU; on an NVIDIA A30 GPU it ends with `Val: 0.8140, Test: 0.8160`):

```text
Restored model: Val: 0.8180, Test: 0.8150

Initial order parameter r: 0.1661
Weak coupling (K=0.05) order parameter r: 0.2541
Strong coupling (K=1.00) order parameter r: 0.9364
Inverse problem (120 steps in 0.82s): true=1.5000, recovered=1.5038, loss=4.51e-06
```

The classifier's docstring covers its other options: `--dataset CiteSeer` or `PubMed`, `--method dopri5` and `--adjoint` (both need `torchdiffeq`), `--sparse` or `--sparse-backend torch_sparse`, and `--checkpoint model.pt`, which saves the weights with the constructor arguments. To reload such a checkpoint for evaluation:

```python
checkpoint = torch.load('model.pt', map_location='cpu')
model = KuramotoGNN(**checkpoint['model_kwargs'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()  # Disable dropout.
```

## Implementation

- **`MessagePassing` hooks:** default `source_to_target` flow (`edge_index[0]` to `edge_index[1]`). `edge_update` computes multi-head attention once from `X(0)` (normalized over incoming edges, averaged over heads); `message` evaluates the weighted sine differences at every solver stage.
- **Input formats:** `edge_index` is the recommended input and needs no compiled extension. Native PyTorch sparse matrices (COO, CSR, CSC) are an alternative, and `torch_sparse.SparseTensor` is supported for code that already uses `torch_sparse`. Sparse inputs use PyG's transposed layout (`adj_t[i, j]` is an edge from `j` to `i`). Since `sin(x_j − x_i) = sin(x_j) cos(x_i) − cos(x_j) sin(x_i)`, `message_and_aggregate` computes the coupling with one sparse product against `[sin X | cos X]` instead of per-edge tensors.
- **Built-in solvers:** `"euler"` and `"rk4"` (3/8 rule) keep `torchdiffeq` optional.
- **Adjoint gradients:** the encoder output reaches the solution as the initial state, as the frequencies, and through the attention weights. In adjoint mode, the frequencies enter the vector field as a separate view of that tensor, so the attention path is not counted twice.
- **Edge handling and validation:** duplicate edges merge the same way for every input format (into one edge with attention; prescribed weights are cast to `x.dtype` and summed). Existing self-loops are kept, and `add_self_loops=True` adds missing ones. `batch` keeps squareplus shifts per graph. Shapes, indices, solver options and `MessagePassing` settings are validated upfront.

## Paper equation vs. released code

The defaults implement the paper's equation. Five optional settings match the released code's Cora configuration:

| Setting | Released-code behavior |
|---|---|
| `mean_field=True` | Mean-field rule `r_i sin(φ_i − x_i)` with the weighted phase sum `φ_i = Σ_j a_ij x_j`; equals pairwise coupling only for nearby phases and unit row sums |
| `normalization="squareplus"` | Squareplus attention normalization |
| `normalize_over="source"` | Normalize attention over each source node's outgoing edges |
| `detach_omega=True` | No gradient through the natural frequencies |
| `clamp=True` (`KuramotoGNN`) | Clamp `X(0)` to `[0, π]` |

That configuration also initializes the query/key weights to `1e-5` and reverses edges on directed graphs; the `KuramotoGNN` docstring gives the complete recipe. We compared it with the released code on Cora only. Cosine/Pearson attention, encoder batch norm, test-time early stopping and the evaluation-count guard of other released configurations are not implemented.

Cora test accuracy (%), released code's protocol (random splits with 20 labels per class, 16 hidden channels, Adamax), mean ± population std over our 10 splits (historical runs on earlier revisions; the paper uses 100 splits × 20 seeds):

| | T = 8, K = 0.9 | T = 12, K = 1 |
|---|---|---|
| Paper, Table 5 | 82.77 ± 1.29 | 85.18 ± 1.35 |
| Released code, our rerun | 80.56 ± 1.50 | 81.26 ± 1.37 |
| PyG, released-code settings | 80.54 ± 1.49 | not run |
| PyG, defaults (paper equation) | 81.61 ± 1.58 | 81.39 ± 1.38 |

With shared weights, the released-code settings reproduce the released code's logits to 1.5e-5 and its gradients to 1e-8, and trained runs differ by at most 3 of 985 test nodes (paired TOST within ±1 point, p = 4e-9). So our implementation reproduces the released *software*, but neither it nor the released code reaches the paper's reported Cora accuracy under our protocol ([comparison](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/README.md), [paper setting](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md#the-papers-cora-setting)).

## Results

Historical results on the public splits (10 runs, mean ± SD, `T = 8`; [summary](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_S/report/summary.md), a separate study revision, not a current-head benchmark; GCN-2 is a two-layer GCN):

| Dataset | KuramotoGNN, K = 1 | GCN-2 | Uncoupled, K = 0 | MLP |
|---|---|---|---|---|
| Cora | 82.02 ± 0.43 | 80.24 ± 1.01 | 57.72 ± 1.01 | 59.70 ± 0.72 |
| Actor | 33.53 ± 1.05 | 30.57 ± 0.76 | 35.92 ± 1.35 | 36.16 ± 1.04 |

Coupling helps on Cora, where neighbors share labels, and hurts on Actor, where GCN-2 also trails the MLP. The accuracy has a cost: in the same study, a KuramotoGNN training step (RK4, step 1) took about 4.2 times as long as a GCN-2 step on Cora (23.3 vs. 5.6 ms on an RTX 2080 Ti) and 6.4 times as long on Actor. Historical experiments show useful long-horizon classification on Cora and PubMed, but not a general advantage over competitive GNNs. The trained Cora dynamics we inspected do not frequency-lock within T = 16, and zero-frequency ablations remove both frequency diversity and the persistent input drive, so they do not isolate the proposed mechanism.

## Validation

Current head `529962bbc` (`529962bbc66a159303c4b3c4f26544c0939d4036`), on Stanford's Sherlock cluster with Python 3.14.2, PyTorch 2.10.0 and torchdiffeq 0.2.5 unless noted ([logs](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_Z6/README.md)):

| Check | Result |
|---|---|
| Tests, A30 MIG GPU, `FULL_TEST=1`, without `torch_sparse` | 239 passed; 12 `SparseTensor` cases skipped |
| Tests, CPU, without `torch_sparse` | 216 passed; 12 `SparseTensor` cases skipped |
| Tests, CPU, `torch_sparse` 0.6.18 | 228 passed |
| Branch coverage (GPU + `SparseTensor` runs) | 99% layer, 100% model |
| Strict mypy (with and without `torch_sparse`); PyG's mypy config | pass; same 9 errors as the base, none in PR files |
| Sphinx; pre-commit | no new warnings; all hooks pass |
| Both examples; PR-body snippets; checkpoint reload (incl. a GPU checkpoint on CPU) | pass |
| CI workflow's steps in the environment of PyG's setup action: Python 3.10, PyTorch 2.12.0 (CPU), `torch_sparse` 0.6.18, `torchdiffeq` 0.2.5 | 228 passed, none skipped; examples run |

<details>
<summary>What the tests cover, and earlier regression evidence</summary>

76 parametrized test functions cover dense references, sparse layouts, gradients (states, frequencies, weights, attention, direct vs. adjoint), analytic uncoupled Jacobians, Euler/RK4 convergence order, permutation and edge-order invariance, batching, duplicates, invalid inputs, reduced precision, autocast, and compiled backward. The examples were also run with both sparse backends, `--adjoint` and `--checkpoint`. The install command above, run verbatim in a fresh environment just before this commit was pushed, installed the branch's previous head `892293071` (which differs only in documentation), and the snippets ran with it.

A broader PyG suite ran on the earlier `25e47d72c` and on the base `ea2c5f62d`: both jobs reached their 135-minute limit at the same test, and of the 5,132 tests completed on both trees, none regressed and 3 failed on both for environmental reasons (partial coverage of an earlier revision, not a full-suite pass). All records are in [EXPERIMENTS.md](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md).

</details>

## Limitations

- **Solver cost:** direct backpropagation stores solver stages. Adjoint mode reduces that memory growth but adds computation. Fixed steps need step-size sensitivity checks, especially with `normalize_over="source"`.
- **Native sparse memory:** when sparse values require gradients, PyTorch 2.10 can form a dense `N × N` gradient; use `edge_index` or `SparseTensor` on large graphs (historical 15–25% memory savings and roughly 2× GPU slowdown apply to native CSR; `SparseTensor` speed is unbenchmarked).
- **Precision:** reduced-precision tests cover edge lists with built-in RK4; use `float32` for adaptive/adjoint solvers, as sparse half-precision support varies.
- **Explainability and mean-field gradient:** `explain=True` is unsupported because preprocessing merges and reorders edges. With `mean_field=True`, the magnitude `r_i` is not differentiable at zero and uses a zero subgradient.

## CI note

`.github/workflows/testing_kuramoto.yml` runs the `torchdiffeq` and `torch_sparse` tests (`FULL_TEST=1`, rejecting missing-`torchdiffeq` skips) and smoke-runs both examples. Upstream GitHub Actions still awaits maintainer approval, so we ran the workflow's steps ourselves in the environment of PyG's setup action (Python 3.10, PyTorch 2.12.0 CPU, `pyg-lib`, `torch_sparse` and `torchdiffeq`, in a `python:3.10` container): all 228 tests passed and the examples ran ([log](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_Z6/README.md)). We are happy to fold it into an existing optional-dependency workflow if maintainers prefer.

## Additional information

CS224W course project; the blog post will be linked when available.
