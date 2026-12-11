# PR description

Opened as [pyg-team/pytorch_geometric#10957](https://github.com/pyg-team/pytorch_geometric/pull/10957), titled "Add `KuramotoConv` and `KuramotoGNN` to `torch_geometric.contrib`". Everything below the line is the PR body for the final commit `d45b4dde6`, as posted on the PR on 2026-12-10. Do not link the blog before it is published.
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

Until this PR is merged, install its branch into an environment that already has PyTorch (this replaces an installed `torch_geometric`). To use the layers in your own code:

```bash
pip install "git+https://github.com/SydneyBlu/kuramoto-gnn.git@kuramoto-gnn"
pip install scipy  # Only needed to read the Planetoid files below.
```

`torchdiffeq` is optional: `pip install torchdiffeq` adds adaptive solvers and `adjoint=True`. The layer can be used without downloading a dataset or installing `torchdiffeq`:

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

To run the examples, clone the branch instead of installing it with `pip install git+...`. [`kuramoto_gnn.py`](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn/examples/contrib/kuramoto_gnn.py) trains the classifier on Cora (restoring the weights with the best validation accuracy before the final evaluation), and [`kuramoto_oscillators.py`](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn/examples/contrib/kuramoto_oscillators.py) runs the oscillator simulation:

```bash
git clone -b kuramoto-gnn https://github.com/SydneyBlu/kuramoto-gnn.git
cd kuramoto-gnn
pip install -e .
pip install scipy  # Needed to read the Planetoid files of Cora.
python examples/contrib/kuramoto_gnn.py --dataset Cora --seed 0
python examples/contrib/kuramoto_oscillators.py
```

On `d45b4dde6`, they end with (the classifier on a CPU; on an NVIDIA A30 GPU it ends with `Val: 0.8140, Test: 0.8160`):

```text
Restored model: Val: 0.8180, Test: 0.8150

Initial order parameter r: 0.1661
Weak coupling (K=0.05) order parameter r: 0.2541
Strong coupling (K=1.00) order parameter r: 0.9364
Inverse problem (120 steps in 0.82s): true=1.5000, recovered=1.5038, loss=4.51e-06
```

The classifier's docstring covers its other options: `--device cpu` (by default, a GPU is used if available), `--dataset CiteSeer` or `PubMed`, `--method dopri5` and `--adjoint` (both need `torchdiffeq`), `--sparse` or `--sparse-backend torch_sparse`, and `--checkpoint model.pt`, which saves the weights with the constructor arguments. To reload such a checkpoint for evaluation:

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

On the layer and model code of the current head (run on `529962bbc`; `d45b4dde6` changes only documentation, the example's `--device` option and a test tolerance), with the example's protocol for every model (public Planetoid split, 200 epochs of Adam, the weights of the best validation epoch; GAT with the learning rate and dropout of PyG's `examples/gat.py`; 5 seeds, mean ± SD; nothing tuned for this table; [script](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/final_benchmark.py), [logs](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_Z7/README.md)):

| Model | Cora acc. (%) | PubMed acc. (%) | Training step, Cora / PubMed (ms) | Peak GPU memory, Cora / PubMed (MiB) |
|---|---|---|---|---|
| MLP (KuramotoGNN's encoder and decoder) | 59.2 ± 1.3 | 72.6 ± 0.9 | 1.5 / 2.6 | 52 / 111 |
| GCN, 2 layers | 82.6 ± 0.3 | 79.4 ± 0.4 | 2.6 / 5.9 | 57 / 160 |
| GAT, 2 layers, 8 heads | 82.4 ± 1.2 | 77.5 ± 0.6 | 3.9 / 11.4 | 65 / 225 |
| KuramotoGNN (`K = 1`, `T = 8`, RK4 step 1) | 81.9 ± 0.5 | 79.2 ± 0.2 | 27.5 / 228.6 | 286 / 1,974 |
| KuramotoGNN, uncoupled (`K = 0`) | 56.7 ± 0.9 | 72.0 ± 0.8 | 27.5 / 228.6 | 286 / 1,974 |

Times are medians on one slice of an NVIDIA A30 (MIG 1g.6gb), from the same runs. KuramotoGNN is competitive with the two-layer GCN (0.7 points lower on Cora, 0.2 on PubMed) and ahead of GAT on PubMed, but not better. Coupling adds 25.2 (Cora) and 7.2 (PubMed) points over the uncoupled model, which stays slightly below the MLP (by 2.5 and 0.6 points). Cost is the main trade-off: at `T = 8`, RK4 evaluates the coupling 32 times per forward pass, so a training step takes about 11× (Cora) and 39× (PubMed) as long as a GCN step, with 5–12× its peak memory. In our earlier experiments (below), the trained Cora dynamics we inspected did not frequency-lock within `T = 16`, and zero-frequency ablations remove both frequency diversity and the persistent input drive, so these results do not isolate the paper's proposed mechanism.

<details>
<summary>Earlier experiments: integration time vs. depth, a heterophilous graph, and the paper's mechanism</summary>

Cora test accuracy (%) as the integration time `T` of KuramotoGNN or the number of GCN layers `L` grows (3 seeds, GPU, an earlier revision with the same numerics; [details](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md#over-smoothing-vs-integration-time), including Dirichlet energy and MAD):

| `T` or `L` | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| KuramotoGNN | 80.5 | 81.7 | 81.6 | 81.5 | 81.0 | 80.9 |
| KuramotoGNN, zero frequencies | 81.1 | 81.4 | 79.5 | 79.3 | 78.1 | 74.1 |
| GCN | 82.6 | 77.2 | 45.0 | 24.0 | 23.1 | 24.4 |

KuramotoGNN stays within a point of its best accuracy up to `T = 64`, while deep GCNs collapse; with zero natural frequencies, accuracy falls by 7 points from `T = 4` to `T = 64`. Integration time is not depth in cost: an epoch at `T = 64` took 0.49 s, against 0.08 s for a 64-layer GCN.

Historical results on the public splits (10 runs, mean ± SD, `T = 8`; [summary](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_S/report/summary.md), a separate study revision, not a current-head benchmark; GCN-2 is a two-layer GCN):

| Dataset | KuramotoGNN, K = 1 | GCN-2 | Uncoupled, K = 0 | MLP |
|---|---|---|---|---|
| Cora | 82.02 ± 0.43 | 80.24 ± 1.01 | 57.72 ± 1.01 | 59.70 ± 0.72 |
| Actor | 33.53 ± 1.05 | 30.57 ± 0.76 | 35.92 ± 1.35 | 36.16 ± 1.04 |

Coupling helps on Cora, where neighbors share labels, and hurts on Actor, where GCN-2 also trails the MLP. The accuracy has a cost: in the same study, a KuramotoGNN training step (RK4, step 1) took about 4.2 times as long as a GCN-2 step on Cora (23.3 vs. 5.6 ms on an RTX 2080 Ti) and 6.4 times as long on Actor. Historical experiments show useful long-horizon classification on Cora and PubMed, but not a general advantage over competitive GNNs.

</details>

## Validation

Current head `d45b4dde6` (`d45b4dde6d911cabb9484e0a71cd321d09047ef9`), on Stanford's Sherlock cluster with Python 3.14.2, PyTorch 2.10.0 and torchdiffeq 0.2.5 unless noted ([logs](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_Z7/README.md)):

| Check | Result |
|---|---|
| Tests, A30 MIG GPU, `FULL_TEST=1`, without `torch_sparse` | 239 passed; 12 `SparseTensor` cases skipped |
| Tests, CPU, without `torch_sparse` | 216 passed; 12 `SparseTensor` cases skipped |
| Tests, CPU, `torch_sparse` 0.6.18 | 228 passed |
| Branch coverage (GPU + `SparseTensor` runs) | 99% layer, 100% model |
| Strict mypy (with and without `torch_sparse`); PyG's mypy config | pass; same 9 errors as the base, none in PR files |
| Sphinx; pre-commit | no new warnings; all hooks pass |
| Both examples; PR-body snippets; checkpoint reload (incl. a GPU checkpoint on CPU) | pass |
| CI workflow's steps in the environment of PyG's setup action: Python 3.10, PyTorch 2.12.0 (CPU), `torch_sparse` 0.6.18, `torchdiffeq` 0.2.5 | 228 passed, none skipped; both examples run |
| PyG's regular test environment (setup action, no `torchdiffeq`) | 193 passed, 35 skipped (all need `torchdiffeq`); both examples run, and `--adjoint` stops with an `ImportError` naming `torchdiffeq` |
| PyTorch and `.[test]` only (no `torchdiffeq`, `torch_sparse`, `pyg-lib` or SciPy) | 187 passed, 41 skipped (the 35 `torchdiffeq` cases and 6 `SparseTensor` cases); the oscillator example runs, the classifier after `pip install scipy` |
| The install and example commands above, verbatim from GitHub, in fresh Python 3.12 environments with only PyTorch 2.15.0 (CPU) from pip | pass: both blocks, the Python blocks above and the checkpoint reload; the clone was at `d45b4dde6` |
| Seed sweep: the tests 20 times with different random inputs, on CPU (with `torch_sparse`) and on the GPU | CPU: all 20 pass; GPU (on `529962bbc`): 19 of 20, one CPU-vs-GPU adjoint gradient in single precision slightly exceeded its absolute tolerance; with the relative tolerance of `d45b4dde6`, that test passes on all 20 seeds |
| Code examples in the docstrings | pass (the three class-docstring examples, and the example's reload and step-size checks on a trained checkpoint) |

<details>
<summary>What the tests cover, and earlier regression evidence</summary>

76 parametrized test functions cover dense references, sparse layouts, gradients (states, frequencies, weights, attention, direct vs. adjoint), analytic uncoupled Jacobians, Euler/RK4 convergence order, permutation and edge-order invariance, batching, duplicates, invalid inputs, reduced precision, autocast, and compiled forward and backward passes (for one configuration). The examples were also run with both sparse backends, `--adjoint`, `--checkpoint` and `--device cpu` on a GPU machine. Every test draws its random inputs from PyTorch's default generator, whose seed is the same in every process; the seed sweep reseeds before each test instead. The clean installs start from a bare `python:3.12` container with nothing but pip's PyTorch wheel; earlier install checks used a virtual environment that could see the cluster's SciPy.

A broader PyG suite ran on the earlier `25e47d72c` and on the base `ea2c5f62d`: both jobs reached their 135-minute limit at the same test, and of the 5,132 tests completed on both trees, none regressed and 3 failed on both for environmental reasons (partial coverage of an earlier revision, not a full-suite pass). All records are in [EXPERIMENTS.md](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md).

</details>

## Limitations

- **Solver cost:** direct backpropagation stores solver stages. Adjoint mode reduces that memory growth but adds computation. Fixed steps need step-size sensitivity checks, especially with `normalize_over="source"`.
- **Native sparse memory:** when sparse values require gradients, PyTorch 2.10 can form a dense `N × N` gradient; use `edge_index` or `SparseTensor` on large graphs (historical 15–25% memory savings and roughly 2× GPU slowdown apply to native CSR; `SparseTensor` speed is unbenchmarked).
- **Precision:** reduced-precision tests cover edge lists with built-in RK4; use `float32` for adaptive/adjoint solvers, as sparse half-precision support varies.
- **Explainability and mean-field gradient:** `explain=True` is unsupported because preprocessing merges and reorders edges. With `mean_field=True`, the magnitude `r_i` is not differentiable at zero and uses a zero subgradient.

## CI note

`.github/workflows/testing_kuramoto.yml` runs the `torchdiffeq` and `torch_sparse` tests (`FULL_TEST=1`, rejecting missing-`torchdiffeq` skips) and smoke-runs both examples. PyG's regular `Testing` workflow does not install `torchdiffeq`, so it covers the dependency-free path. All six workflows on this PR are awaiting maintainer approval, so we ran both ourselves in the environment of PyG's setup action (Python 3.10, PyTorch 2.12.0 CPU, `pyg-lib` and `torch_sparse`, in a `python:3.10` container): with `torchdiffeq` (the new workflow), all 228 tests passed and none were skipped; without it (the regular `Testing` environment), 193 passed and the 35 `torchdiffeq` cases were skipped ([log](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_Z7/README.md)). We are happy to fold it into an existing optional-dependency workflow if maintainers prefer.

## Additional information

CS224W course project; the blog post will be linked when available.
