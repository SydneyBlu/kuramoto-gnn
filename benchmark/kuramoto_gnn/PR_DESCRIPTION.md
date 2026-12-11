# PR description

Opened as [pyg-team/pytorch_geometric#10957](https://github.com/pyg-team/pytorch_geometric/pull/10957), titled "Add `KuramotoConv` and `KuramotoGNN` to `torch_geometric.contrib`". Everything below the line is the PR body for the final commit `9f6245199`, as posted on the PR on 2026-12-10. Do not link the blog before it is published.

---

## Summary

As GNNs get deeper, repeated message passing can make node representations increasingly similar, a problem known as over-smoothing. [KuramotoGNN (Nguyen et al., AISTATS 2024)](https://arxiv.org/abs/2311.03260) approaches this problem with coupled oscillators.

Each feature channel of a node is the phase of an oscillator, so a node has one phase and one natural frequency per channel. Instead of aggregating neighboring features into a new embedding, message passing computes how neighboring phases change each oscillator's velocity, and an ODE solver integrates these dynamics up to time `T`:

`dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)`.

`K` is the coupling strength and `a_ij` an attention coefficient or edge weight; by default, the encoded input supplies both the initial phases and the natural frequencies (`Ω = X(0)`). Oscillators with different frequencies can rotate at a common speed while keeping different phases, which the paper uses to let neighbors exchange information without becoming indistinguishable.

![Toy simulation: with equal natural frequencies the phases converge to one trajectory; with distinct frequencies they rotate at a common speed but keep their phase offsets](https://raw.githubusercontent.com/SydneyBlu/kuramoto-gnn/blog-rewrite/blog/sync_regimes.png)

*Toy simulation (14 nodes, not a trained model): equal frequencies converge to one phase trajectory; distinct frequencies share a speed and keep their offsets, for these simulation settings.*

This PR adds two components to `torch_geometric.contrib`:

- `KuramotoConv` (`torch_geometric.contrib.nn.conv`): a `MessagePassing` operator that integrates these dynamics from `X(0)` to `X(T)`, with coupling weights from attention or `edge_weight`, and natural frequencies from the input or `omega`.
- `KuramotoGNN` (`torch_geometric.contrib.nn.models`): a node-level prediction model (input dropout, linear encoder, `KuramotoConv`, ReLU, dropout, linear decoder).

It also adds two examples, tests, docs, a changelog entry and a CI workflow. Euler and RK4 are built in, so the optional `torchdiffeq` is only needed for adaptive solvers and adjoint differentiation.

**Why use it.** Not as a faster or more accurate replacement for a two-layer GCN (see Results), but as a continuous-depth GNN with a different propagation mechanism, an operator for studying representations over long integration times, and, with attention off, a differentiable simulator of the classical Kuramoto model on a graph.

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

`mean_field`, `normalization="squareplus"`, `normalize_over="source"`, `detach_omega` and `clamp` only reproduce the authors' released code; `adjoint` and `solver_kwargs` are further numerical controls.

To run the examples, clone the branch instead of installing it with `pip install git+...`. [`kuramoto_gnn.py`](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn/examples/contrib/kuramoto_gnn.py) trains the classifier on Cora. [`kuramoto_oscillators.py`](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn/examples/contrib/kuramoto_oscillators.py) simulates the classical Kuramoto model on `KarateClub`, then recovers a coupling strength by learning one shared scale of the edge weights through `KuramotoConv` (`attention=False`, the constructor's `coupling` fixed at 1).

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

Other options of the classifier: `--device cpu`, `--dataset CiteSeer` or `PubMed`, `--method dopri5` and `--adjoint` (both need `torchdiffeq`), `--sparse` or `--sparse-backend torch_sparse`, and `--checkpoint model.pt` (weights and constructor arguments), which reloads with:

```python
checkpoint = torch.load('model.pt', map_location='cpu')
model = KuramotoGNN(**checkpoint['model_kwargs'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()  # Disable dropout.
```

## Implementation

- **Message passing:** default `source_to_target` flow. `edge_update` computes multi-head attention once from `X(0)` (normalized over incoming edges, averaged over heads); `message` evaluates the weighted sine differences at every solver stage.
- **Solvers:** built-in `"euler"` and `"rk4"` (3/8 rule); other methods and `adjoint=True` use `torchdiffeq`. In adjoint mode, the frequencies enter as a separate view of the encoder output, so the attention path is not counted twice.
- **Input formats:** `edge_index` is recommended (no compiled extension); native sparse matrices (COO, CSR, CSC) and `torch_sparse.SparseTensor` use PyG's transposed layout and compute the coupling with one sparse product against `[sin X | cos X]`, via `sin(x_j − x_i) = sin(x_j) cos(x_i) − cos(x_j) sin(x_i)`. All formats implement the same dynamics and agree within the tests' numerical tolerances.
- **Edges and checks:** duplicate edges merge the same way for every format; existing self-loops are kept, and `add_self_loops=True` adds missing ones. Inputs and settings are validated upfront.

## Validation

Checks of `d45b4dde6` (the PR head `9f6245199` only corrects one docstring sentence; Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5; a CPU with 4 threads or one NVIDIA A30 MIG 1g.6gb slice, unless noted; [validation records](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_Z7/README.md)):

| Check | Result |
|---|---|
| Tests, CPU, without `torch_sparse` | 216 passed; 12 `SparseTensor` cases skipped |
| Tests, CPU, `torch_sparse` 0.6.18 | 228 passed |
| Tests, A30 GPU, `FULL_TEST=1`, without `torch_sparse` | 239 passed (23 cases on `cuda:0`, including 9 reduced-precision and autocast cases); 12 `SparseTensor` cases skipped |
| Branch coverage (GPU + `SparseTensor` runs) | 99% layer, 100% model |
| Strict mypy (with and without `torch_sparse`); PyG's mypy config | pass; same 9 errors as the base `ea2c5f62d`, none in PR files |
| Sphinx; pre-commit | no new warnings; all hooks pass |
| Both examples; the docstring examples; the Python blocks of this description; checkpoint reload (incl. a GPU checkpoint on CPU) | pass |
| The install and example commands above, verbatim from GitHub, in fresh `python:3.12` containers with only PyTorch 2.15.0 (CPU) from pip | pass, including the Python blocks and the checkpoint reload; the clone was at `d45b4dde6` |

The 76 parametrized test functions cover dense references, sparse layouts, gradients (including direct vs. adjoint), analytic uncoupled Jacobians, Euler/RK4 convergence order, invariances, batching, invalid inputs, reduced precision and compiled passes.

**CI.** The new `testing_kuramoto.yml` runs the Kuramoto tests with `torchdiffeq` and `torch_sparse` (`FULL_TEST=1`, failing on missing-`torchdiffeq` skips) and smoke-runs both examples; PyG's regular `Testing` workflow covers the dependency-free path. The six upstream workflow runs on this PR await maintainer approval and have not run. Reproduced locally in PyG's setup-action environment (details below), the new workflow's steps pass 228 tests (none skipped) and the regular environment 193 (35 `torchdiffeq` skips). We are happy to fold the dedicated workflow into an existing optional-dependency workflow if maintainers prefer.

<details>
<summary>Detailed validation: CI environments, seed sweep, sparse-format check, earlier regression run</summary>

- **CI environments.** PyG's setup action (Python 3.10, PyTorch 2.12.0 CPU, `pyg-lib`, `torch_sparse` 0.6.18) in a `python:3.10` container. With `torchdiffeq` 0.2.5 (the new workflow's steps): 228 passed, none skipped; both examples ran. Without `torchdiffeq` (PyG's regular test environment): 193 passed, 35 skipped (all need `torchdiffeq`); both examples ran, and `--adjoint` stops with an `ImportError` naming `torchdiffeq`. PyTorch and `.[test]` only (no `torchdiffeq`, `torch_sparse`, `pyg-lib` or SciPy): 187 passed, 41 skipped (the 35 `torchdiffeq` cases and 6 `SparseTensor` cases); the oscillator example ran, and the classifier after `pip install scipy`.
- **Seed sweep.** Every test draws its random inputs from PyTorch's default generator, whose seed is the same in every process, so we also ran the tests 20 times with a reseed before each test, on `529962bbc` (same layer and model code). CPU with `torch_sparse`: all 20 seeds pass all 228 tests. GPU: 19 of 20 pass; with one seed, a CPU-vs-GPU adjoint gradient in single precision with adaptive steps exceeded its absolute tolerance of `1e-4` (2.3846 vs. 2.3847 as printed). `d45b4dde6` compares these gradients with a relative tolerance (`rtol=1e-3`, `atol=1e-4`), and that test passes on all 20 seeds.
- **Sparse formats.** A separate float64 script (`sparse_tensor_check.py`) requires the logits and parameter gradients for `SparseTensor` and CSR inputs on Cora to match those for `edge_index` inputs to `1e-10`. In the default setting (attention normalized over incoming edges) they agree to 6e-17 (logits), but 5 of its 9 comparisons miss the threshold, by 2e-9 to 2e-6: these deliberately combine coefficient sums far above one (34.8 with attention normalized over source nodes, 87.6 with random edge weights) with RK4 at step size 1, which amplifies the different rounding of the sparse `[sin X | cos X]` product. A conditioning-aware check (`sparse_conditioning_check.py`) passes: one vector-field evaluation and RK4 at step 0.02 agree to rounding, and `edge_index` outputs themselves change as much under a 1e-15 relative input perturbation, so the records attribute the misses to the conditioning of the integration, not to an error in the sparse code path.
- **Example options.** The examples were also run with both sparse backends, `--adjoint`, `--checkpoint` and `--device cpu` on a GPU machine.
- **Earlier regression run.** A broader PyG suite ran on the earlier `25e47d72c` and on the base `ea2c5f62d`: both runs reached their time limit at the same test, and of the 5,132 tests completed on both trees, none regressed and 3 failed on both for environmental reasons (partial coverage of an earlier revision, not a full-suite pass).

</details>

## Results

Current layer and model code (run on `529962bbc`; `d45b4dde6` changes only documentation, the example's `--device` option and a test tolerance). Every model uses the example's protocol (public Planetoid split, 200 epochs of Adam, best-validation weights; GAT with the learning rate and dropout of `examples/gat.py`; 5 seeds, mean ± SD; nothing tuned), on one NVIDIA A30 MIG 1g.6gb slice:

| Model | Cora acc. (%) | PubMed acc. (%) | Training step, Cora / PubMed (ms) | Peak GPU memory, Cora / PubMed (MiB) |
|---|---|---|---|---|
| MLP (KuramotoGNN's encoder and decoder) | 59.2 ± 1.3 | 72.6 ± 0.9 | 1.5 / 2.6 | 52 / 111 |
| GCN, 2 layers | 82.6 ± 0.3 | 79.4 ± 0.4 | 2.6 / 5.9 | 57 / 160 |
| GAT, 2 layers, 8 heads | 82.4 ± 1.2 | 77.5 ± 0.6 | 3.9 / 11.4 | 65 / 225 |
| KuramotoGNN (`K = 1`, `T = 8`, RK4 step 1) | 81.9 ± 0.5 | 79.2 ± 0.2 | 27.5 / 228.6 | 286 / 1,974 |
| KuramotoGNN, uncoupled (`K = 0`) | 56.7 ± 0.9 | 72.0 ± 0.8 | 27.5 / 228.6 | 286 / 1,974 |

KuramotoGNN is competitive with the two-layer GCN (0.7 points lower on Cora, 0.2 on PubMed) and ahead of GAT on PubMed, but not better; coupling adds 25.2 and 7.2 points over `K = 0`. At `T = 8`, RK4 evaluates the coupling 32 times per forward pass, so a training step takes about 11× (Cora) and 39× (PubMed) as long as a GCN step, with 5–12× its peak memory.

**Released code.** The defaults implement the paper's equation; five optional settings select the variants of the authors' released code (below). This configuration, a recipe in the `KuramotoGNN` docstring, is the one we checked against the released code on Cora: with shared weights, it reproduces the released code's logits to 1.5e-5, and trained runs differ by at most 3 of 985 test nodes per split, but neither implementation reaches the paper's reported Cora accuracy (historical runs on earlier revisions). The experiment report compares the two codes on the other datasets of the paper's Table 1 (on CiteSeer and PubMed, 25 of 30 paired runs end with the same test accuracy) and also covers its heterophilous and ogbn-arxiv benchmarks.

<details>
<summary>Paper equation vs. released code: the five compatibility settings and the Cora comparison</summary>

| Setting | Released-code behavior |
|---|---|
| `mean_field=True` | Mean-field rule `r_i sin(φ_i − x_i)` with the weighted phase sum `φ_i = Σ_j a_ij x_j` in place of the circular mean, so it generally differs from the paper's pairwise interaction rule |
| `normalization="squareplus"` | Squareplus attention normalization |
| `normalize_over="source"` | Normalize attention over each source node's outgoing edges |
| `detach_omega=True` | No gradient through the natural frequencies |
| `clamp=True` (`KuramotoGNN`) | Clamp `X(0)` to `[0, π]` |

The released code's Cora configuration also initializes the query/key weights to `1e-5` and reverses edges on directed graphs; the `KuramotoGNN` docstring gives the complete recipe. Cosine/Pearson attention, encoder batch norm, test-time early stopping and the evaluation-count guard of other released configurations are not implemented.

Cora test accuracy (%), released code's protocol (random splits with 20 labels per class, 16 hidden channels, Adamax), mean ± population std over our 10 splits (historical runs on earlier revisions; the paper uses 100 splits × 20 seeds):

| | T = 8, K = 0.9 | T = 12, K = 1 |
|---|---|---|
| Paper, Table 5 | 82.77 ± 1.29 | 85.18 ± 1.35 |
| Released code, our rerun | 80.56 ± 1.50 | 81.26 ± 1.37 |
| PyG, released-code settings | 80.54 ± 1.49 | not run |
| PyG, defaults (paper equation) | 81.61 ± 1.58 | 81.39 ± 1.38 |

With shared weights, the released-code settings reproduce the released code's logits to 1.5e-5 and its gradients to 1e-8; trained on the same 10 splits, the two are equivalent within ±1 point (paired TOST, p = 4e-9). So our implementation reproduces the released *software*, but neither it nor the released code reaches the paper's reported Cora accuracy under our protocol. On CiteSeer and PubMed, the runs that do not end with the same test accuracy as the released code differ by at most 0.32 points; the comparisons on CiteSeer, PubMed, CoauthorCS, Computers and Photo ran on `e0cd40a4e`.

</details>

<details>
<summary>Earlier experiments: integration time vs. depth (with GCNII), a heterophilous graph, and the paper's mechanism</summary>

Cora test accuracy (%) as the integration time `T` of KuramotoGNN or the number of GCN layers `L` grows (3 seeds, GPU, on `c08d9dee1`, an earlier revision with the same numerics; Dirichlet energy and MAD are in the experiment report):

| `T` or `L` | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| KuramotoGNN | 80.5 | 81.7 | 81.6 | 81.5 | 81.0 | 80.9 |
| KuramotoGNN, zero frequencies | 81.1 | 81.4 | 79.5 | 79.3 | 78.1 | 74.1 |
| GCN | 82.6 | 77.2 | 45.0 | 24.0 | 23.1 | 24.4 |

KuramotoGNN stays within a point of its best accuracy up to `T = 64`, while deep GCNs collapse; with zero natural frequencies, accuracy falls by 7 points from `T = 4` to `T = 64`. Keeping accuracy at depth is not unique to KuramotoGNN: with the same protocol (3 seeds, on `3b84d330a`), GCNII, which PyG already provides (`GCN2Conv`), reaches its best accuracy at 64 layers on all three citation networks: 84.3% on Cora (ahead of KuramotoGNN at any `T`), 71.1% on CiteSeer and 79.7% on PubMed.

Results on the public splits from a separate study on `8145167d1` (10 runs, mean ± SD, `T = 8`; not a current-head benchmark; GCN-2 is a two-layer GCN):

| Dataset | KuramotoGNN, K = 1 | GCN-2 | Uncoupled, K = 0 | MLP |
|---|---|---|---|---|
| Cora | 82.02 ± 0.43 | 80.24 ± 1.01 | 57.72 ± 1.01 | 59.70 ± 0.72 |
| Actor | 33.53 ± 1.05 | 30.57 ± 0.76 | 35.92 ± 1.35 | 36.16 ± 1.04 |

Coupling helps on Cora, where neighbors share labels, and hurts on Actor, where GCN-2 also trails the MLP. These experiments show useful long-horizon classification on Cora and PubMed, but not a general advantage over competitive GNNs. They also do not isolate the paper's proposed mechanism: the trained Cora dynamics we inspected did not frequency-lock within `T = 16`, and zero-frequency ablations remove both frequency diversity and the persistent input drive.

</details>

## Limitations

- **Solver cost:** see Results. Direct backpropagation stores solver stages; adjoint mode saves that memory at extra computation. Fixed steps need step-size checks, especially with `normalize_over="source"`.
- **Native sparse memory:** when sparse values require gradients, PyTorch 2.10 can form a dense `N × N` gradient; use `edge_index` or `SparseTensor` on large graphs.
- **Precision:** reduced precision is tested only for edge lists with built-in RK4; use `float32` for adaptive/adjoint solvers.
- **Supported configurations:** sum aggregation (`aggr="add"`), `node_dim=0` and `decomposed_layers=1` only; `explain=True` is unsupported because preprocessing merges and reorders edges. With `mean_field=True`, `r_i` uses a zero subgradient where it is zero.

## Additional information

The [experiment report](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md) has all experiments, including the historical ones; the [validation records](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/results/sherlock_Z7/README.md) hold the logs and scripts of the checks and benchmark above.

We would welcome maintainer input on whether to keep the dedicated workflow or fold its tests into an existing one, and whether the released-code compatibility settings (off by default) belong in `contrib`.

CS224W course project; the blog post will be linked when available.
