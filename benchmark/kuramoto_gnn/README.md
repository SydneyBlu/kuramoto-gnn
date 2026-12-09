# KuramotoGNN: PyG vs. official implementation

Compares `torch_geometric.contrib.nn.models.KuramotoGNN` against the [official KuramotoGNN code](https://github.com/Fsoft-AIC/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach) on Cora.
This directory is not part of the upstream PR (it lives on the `kuramoto-gnn-comparison` branch).
Further experiments behind the blog post (public split with matched baselines, over-smoothing vs. integration time, embeddings of shallow and deep models, synchronization, solvers and cost, and an ablation of the official settings) are in [`EXPERIMENTS.md`](EXPERIMENTS.md).
Submission manifest: see [`SUBMISSION.md`](SUBMISSION.md) for the submitted revisions, validation checks, and experiment applicability.

## Where each term is computed

`KuramotoConv` integrates `dx_i/dt = ω_i + K Σ_j a_ij sin(x_j − x_i)` from `X(0)` to `X(T)`, with `Ω = X(0)` by default. `KuramotoGNN` wraps it between a linear encoder and a linear decoder. N is the number of nodes, C the number of channels, H the number of heads, d the channels per head, and E the number of edges, including self-loops.

| Term | Where it is computed | Shape |
| --- | --- | --- |
| `X(0)` | `KuramotoGNN.encoder`, a `Linear` layer after input dropout | `[N, C]` |
| `Ω` | `omega = x if omega is None else omega` in `KuramotoConv.forward` | `[N, C]` |
| `a_ij` | `lin_query` and `lin_key`, then `edge_updater` → `edge_update`, once per forward pass | `[N, H, d]` → `[E, H]` → `[E]` |
| `Σ_j a_ij sin(x_j − x_i)` | `propagate` → `message` for `edge_index`; `message_and_aggregate` (one sparse-dense product) for sparse matrices | `[E, C]` → `[N, C]` |
| `ω_i + K · coupling` | the `vector_field` closure in `forward` | `[N, C]` |
| `X(T)` | `_integrate`: built-in Euler or RK4, or `torchdiffeq` | `[N, C]` |
| Class scores | activation (ReLU by default), dropout, `KuramotoGNN.decoder` | `[N, classes]` |

## Setup

The official code targets `torch==1.8.1` / `torch-geometric==1.7.0`.
`official_compat.py` makes it importable on current PyTorch and PyG without modifying it:
`torch_sparse.spmm` and the `torch_scatter` functions on the Cora path are re-implemented via `torch_geometric.utils.scatter`, and modules only needed for graph rewiring and OGB (`pykeops`, `numba`, `ogb`) are stubbed out.

```bash
pip install torchdiffeq scikit-learn six
python compare_official.py --official_src /path/to/Reducing-Over-smoothing-via-a-Kuramoto-Model-based-Approach/src
```

Each process needs several GB of RAM, since both models backpropagate through all ~600 `dopri5` function evaluations of a forward pass.
Runs can be sharded over processes via `--first_run`/`--runs` (use `--skip_numerics` for all but one shard) if memory allows, and the shard logs merged via `python summarize.py results/*.log`.

The official model is configured as `run_GNN.py --method dopri5 --time 8 --coupling_strength 0.9 --no_early --dataset Cora` configures it:
T = 8 and K = 0.9 (two of the values that `file_run_many_time.sh` sweeps; `best_params.py` stores no KuramotoGNN setting for Cora), the Cora entry of `best_params.py` with the overrides that `run_GNN.py` applies to KuramotoGNN (among them `hidden_dim=16`, its command-line default, instead of the stored 80, and `add_source=False`), 20 labels per class on the largest connected component, and `dopri5` with `atol = tol_scale * 1e-7`, `rtol = tol_scale * 1e-9`.
The PyG model reproduces it via

```python
KuramotoGNN(..., clamp=True, mean_field=True, detach_omega=True,
            normalization='squareplus', normalize_over='source',
            method='dopri5', heads=8, attention_channels=128, ...)
```

and is fed `edge_index.flip(0)`, since the official code aggregates from `edge_index[1]` into `edge_index[0]`.
All PyG models start from the official model's weights, including its query and key weights, which the official code initializes to the constant 1e-5.

## What is compared

1. **Numerics.** Both models share weights; logits, gradients of the training loss, and the number of ODE function evaluations (NFE) are compared in eval mode.
1. **Training.** For each run, both models start from the same initialization, use the same random split (as in `run_GNN.py`) and the same dropout masks, and follow the official training loop (Adamax, gradient clipping at 5, best-validation test accuracy, patience 100). As in `run_GNN.py`, the loop runs `range(1, epochs)`, i.e., 99 epochs for `epoch=100`, so the patience never ends a run.
   A third model, `PyG (paper equation)`, uses the layer defaults instead: the exact Kuramoto coupling `sum_j a_ij sin(x_j - x_i)`, softmax attention normalized over target nodes, no clamp and no detached frequencies.

## Results

**Numerics** (shared weights, eval mode): logits agree to `1.5e-5` (max. absolute value `6.3`), gradients of the training loss w.r.t. all shared parameters agree to `1e-8`, and both models take exactly 578 ODE function evaluations.

**Training** (10 runs; test accuracy in %, mean ± population std over runs):

| Model | Test accuracy |
| --- | --- |
| Official | 80.56 ± 1.50 |
| PyG (official options) | 80.54 ± 1.49 |
| PyG (paper equation) | 81.61 ± 1.58 |

Per run, official and `PyG (official options)` differ by 0.10 points on average (at most 0.30, i.e., 3 of 985 test nodes), and their training losses by at most `5.6e-3`.
`PyG (paper equation)` is ahead of the official configuration on all 10 splits and trains 11–21x faster than the two official-option models on the same machine.
Note that this is a comparison of two configurations that differ in five settings at once (exact vs. mean-field coupling, softmax vs. squareplus, target vs. source normalization, no clamp, and gradients through the natural frequencies), so it does not show which of these changes causes the difference.
The [ablation](EXPERIMENTS.md#ablation-of-the-official-settings) changes them one at a time: normalizing attention over source nodes lowers accuracy on all 10 splits (by 4.5 points on average) and causes the slower training, while the other four settings change accuracy by less than 0.4 points on average each on their own.
None of these experiments varies the integration time, so they test the fidelity of the implementation and its accuracy on Cora, not resistance to over-smoothing.

| Run | Split seed | Official | PyG (official options) | PyG (paper equation) | Max train-loss diff |
| --- | --- | --- | --- | --- | --- |
| 0 | 684 | 82.03 | 82.03 | 83.55 | 1.9e-03 |
| 1 | 37 | 81.83 | 81.52 | 82.84 | 3.4e-03 |
| 2 | 168 | 80.51 | 80.71 | 81.32 | 5.6e-03 |
| 3 | 874 | 77.36 | 77.46 | 77.87 | 4.1e-03 |
| 4 | 122 | 80.00 | 80.00 | 80.20 | 1.3e-03 |
| 5 | 867 | 80.91 | 80.91 | 81.83 | 3.8e-06 |
| 6 | 906 | 80.41 | 80.20 | 81.22 | 1.7e-03 |
| 7 | 175 | 83.05 | 83.15 | 83.25 | 1.5e-04 |
| 8 | 451 | 80.30 | 80.30 | 81.62 | 7.3e-04 |
| 9 | 382 | 79.19 | 79.09 | 82.44 | 1.6e-03 |

Runs 0–3 ran on a laptop CPU and runs 4–9 on Stanford FarmShare CPU nodes, all with `torch==2.14.1` and `torchdiffeq==0.2.5`.
Each run trains all three models on the same machine, so per-run comparisons are unaffected; absolute training times are not comparable across runs.
The raw logs of all runs are in [`results/`](results), with [`results/run_all.sh`](results/run_all.sh) for the laptop runs and [`results/status.txt`](results/status.txt) recording where each run finished (runs 4 and 5 ran out of memory on the laptop and were rerun on FarmShare).

**Code version.** These runs used the `KuramotoGNN` code of `114e95ed1` with the benchmark scripts of `78769f21c` (run 0 may have started just before that commit, which only reduces the memory use of the numerics check).
That code predates five later commits on `kuramoto-gnn` (`827d809c2`, `dc34b1df6`, `f18bf1c82`, `bdca20a70` and `ab160ff54`: sparse-input gradients, documentation, edge weights in place of attention, and input validation with edge-case fixes), which were merged into this branch afterwards.
Loading the same weights into both versions and evaluating both PyG configurations on Cora (eval mode) gives bitwise identical logits and parameter gradients, so the results above apply unchanged to the submitted code.
The later commit `8b3c02a33` only adds type annotations, replaces a flag by an equivalent `isinstance` check in two places and rewords two passages of the `KuramotoConv` docstring, and changes no computation.
The commits after it, up to the final `8145167d1`, add documentation, argument checks and tests (`e0cd40a4e`, `4fe7a74ed`, `08ad2b28d`); evaluate squareplus and the mean-field magnitude in forms that leave the values unchanged for ordinary scores and wherever r ≥ 10⁻⁶, and make `reset_parameters` reset a learnable activation (`b581d4d16`); and add or restrict settings these runs do not use (`8145167d1`: an optional `batch` vector for squareplus attention in mini-batches, edge weights only with `attention=False`, dtype casts of edge weights, and checks of non-finite arguments).
We did not rerun this comparison on them; see the code version in [`EXPERIMENTS.md`](EXPERIMENTS.md) for the experiments that ran on later commits.
