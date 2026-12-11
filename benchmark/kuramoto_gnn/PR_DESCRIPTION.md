# PR description

Opened as [pyg-team/pytorch_geometric#10957](https://github.com/pyg-team/pytorch_geometric/pull/10957), titled "Add `KuramotoConv` and `KuramotoGNN` to `torch_geometric.contrib`". Everything below the line is the PR body for the final commit `55783b954`, as posted on the PR on 2026-12-10. Do not link the blog before it is published.

---

## Summary

This PR implements [KuramotoGNN (Nguyen et al., AISTATS 2024)](https://arxiv.org/abs/2311.03260), a continuous-depth GNN inspired by coupled oscillators. It targets over-smoothing, where repeated message passing makes node representations increasingly similar as GNNs get deeper.

In a conventional graph convolution such as a GCN, aggregated neighbor messages become the new node embedding. Here, messages instead determine how each node's features evolve over time: each feature channel of a node is an oscillator phase (with one phase and one natural frequency per channel), neighbors change each other's oscillator velocities, and an ODE solver integrates these dynamics up to time `T`:

`dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)`.

`K` is the coupling strength and `a_ij` an attention coefficient or edge weight; by default, the encoded input supplies both the initial phases and the natural frequencies (`Ω = X(0)`). Oscillators with different frequencies can rotate at a common speed while keeping different phases, which the paper uses to let neighbors exchange information without becoming indistinguishable.

![Toy simulation: with equal natural frequencies the phases converge to one trajectory; with distinct frequencies they rotate at a common speed but keep their phase offsets](https://raw.githubusercontent.com/SydneyBlu/kuramoto-gnn/blog-rewrite/blog/sync_regimes.png)

*Toy simulation (14 nodes, not a trained model): equal frequencies converge to one phase trajectory; distinct frequencies share a speed and keep their offsets, for these simulation settings.*

This PR adds two components to `torch_geometric.contrib`:

- `KuramotoConv` (`torch_geometric.contrib.nn.conv`): a `MessagePassing` operator that integrates these dynamics from `X(0)` to `X(T)`, with coupling weights from attention or `edge_weight`, and natural frequencies from the input or `omega`.
- `KuramotoGNN` (`torch_geometric.contrib.nn.models`): a node-level prediction model (input dropout, linear encoder, `KuramotoConv`, ReLU, dropout, linear decoder).

It also adds two examples, tests, docs, a changelog entry and a CI workflow. Euler and RK4 are built in, so the optional `torchdiffeq` is only needed for adaptive solvers and adjoint differentiation. With `attention=False`, `KuramotoConv` can also simulate classical coupled oscillators with prescribed frequencies (`omega`) and edge weights (`edge_weight`).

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

`mean_field`, `normalization="squareplus"`, `normalize_over="source"`, `detach_omega` and `clamp` are released-code compatibility settings (off by default) for reproducing the authors' implementation; `adjoint` and `solver_kwargs` are further numerical controls.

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

Other options of the classifier: `--device cpu`, `--dataset CiteSeer` or `PubMed`, `--method dopri5` and `--adjoint` (both need `torchdiffeq`), and `--sparse` or `--sparse-backend torch_sparse`. To save the restored weights and constructor arguments, add `--checkpoint model.pt`:

```bash
python examples/contrib/kuramoto_gnn.py --dataset Cora --seed 0 --checkpoint model.pt
```

The checkpoint then reloads with:

```python
import torch
from torch_geometric.contrib.nn.models import KuramotoGNN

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

## Results

Benchmark of the current layer and model code (run on `529962bbc`, which has the same layer and model code as the PR head apart from documentation). Every model uses the example's protocol (public Planetoid split, 200 epochs of Adam, best-validation weights; GAT with the learning rate and dropout of `examples/gat.py`; 5 seeds, mean ± SD; nothing tuned), on one NVIDIA A30 MIG 1g.6gb slice:

| Model | Cora acc. (%) | PubMed acc. (%) | Training step, Cora / PubMed (ms) | Peak GPU memory, Cora / PubMed (MiB) |
|---|---|---|---|---|
| MLP (KuramotoGNN's encoder and decoder) | 59.2 ± 1.3 | 72.6 ± 0.9 | 1.5 / 2.6 | 52 / 111 |
| GCN, 2 layers | 82.6 ± 0.3 | 79.4 ± 0.4 | 2.6 / 5.9 | 57 / 160 |
| GAT, 2 layers, 8 heads | 82.4 ± 1.2 | 77.5 ± 0.6 | 3.9 / 11.4 | 65 / 225 |
| KuramotoGNN (`K = 1`, `T = 8`, RK4 step 1) | 81.9 ± 0.5 | 79.2 ± 0.2 | 27.5 / 228.6 | 286 / 1,974 |
| KuramotoGNN, uncoupled (`K = 0`) | 56.7 ± 0.9 | 72.0 ± 0.8 | 27.5 / 228.6 | 286 / 1,974 |

KuramotoGNN's accuracy is comparable to the two-layer GCN and GAT on both datasets, and coupling adds 25.2 (Cora) and 7.2 (PubMed) points over `K = 0`. At `T = 8`, RK4 evaluates the coupling 32 times per forward pass, so a training step takes about 11× (Cora) and 39× (PubMed) as long as a GCN step, with 5–12× its peak memory.

**Released code.** The defaults implement the paper's equation; the five compatibility settings introduced under Usage select the variants of the authors' released code (see the `KuramotoGNN` docstring for the complete recipe). With shared weights, this configuration reproduces the released code's Cora logits to 1.5e-5. Trained on the same 10 random Cora splits, the two differ by at most 3 of 985 test nodes per split, and on CiteSeer and PubMed 25 of 30 paired runs end with the same test accuracy. Neither implementation reaches the paper's reported Cora accuracy under our protocol (at `T = 12`: 81.3% for the released code and 81.4% for our defaults, against 85.2% in the paper; these runs used earlier revisions of this code).

**Earlier experiments.** On Cora, KuramotoGNN stayed within a point of its best accuracy up to `T = 64` (3 seeds), while plain GCNs fell to about 24% from 16 layers on; GCNII, which PyG already provides (`GCN2Conv`), also keeps its accuracy at depth (84.3% at 64 layers). Coupling helps on Cora, where neighbors share labels, and hurts on the heterophilous Actor graph (33.5% with `K = 1` vs. 35.9% with `K = 0`). The trained Cora dynamics we inspected did not frequency-lock within `T = 16`. These experiments show useful long-horizon classification, not a general advantage over competitive GNNs.

## Testing

The 76 parametrized test functions check agreement with a dense reference implementation of the equations, gradients (including direct vs. adjoint and analytic uncoupled Jacobians), Euler/RK4 solver convergence order, sparse formats, invariances, mini-batching, invalid inputs, reduced precision, compiled passes, and checkpoint reload.

Checks of `d45b4dde6` (the PR head `55783b954` changes only docstrings since; Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5; a CPU with 4 threads or one NVIDIA A30 MIG 1g.6gb slice, unless noted):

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

**CI.** The new `testing_kuramoto.yml` runs the Kuramoto tests with `torchdiffeq` and `torch_sparse` (`FULL_TEST=1`, failing on missing-`torchdiffeq` skips) and smoke-runs both examples; PyG's regular `Testing` workflow covers the dependency-free path. The six upstream workflow runs on this PR await maintainer approval and have not run. Reproduced locally in PyG's setup-action environment, the new workflow's steps pass 228 tests (none skipped) and the regular environment 193 (35 `torchdiffeq` skips).

## Limitations

- **Solver cost:** see Results. Direct backpropagation stores solver stages; adjoint mode saves that memory at extra computation. Fixed steps need step-size checks, especially with `normalize_over="source"`.
- **Native sparse memory:** when sparse values require gradients, PyTorch 2.10 can form a dense `N × N` gradient; use `edge_index` or `SparseTensor` on large graphs.
- **Precision:** reduced precision is tested only for edge lists with built-in RK4; use `float32` for adaptive/adjoint solvers.
- **Supported configurations:** sum aggregation (`aggr="add"`), `node_dim=0` and `decomposed_layers=1` only; `explain=True` is unsupported because preprocessing merges and reorders edges. With `mean_field=True`, `r_i` uses a zero subgradient where it is zero.

## Additional information

The supporting experiments, validation logs and benchmark scripts are kept separately in an [experiment report](https://github.com/SydneyBlu/kuramoto-gnn/blob/kuramoto-gnn-comparison/benchmark/kuramoto_gnn/EXPERIMENTS.md).

We would welcome maintainer input on whether to keep the dedicated workflow or fold its tests into an existing one, and whether the released-code compatibility settings (off by default) belong in `contrib`.

CS224W course project; the blog post will be linked when available.
