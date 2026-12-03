# KuramotoGNN experiments on Cora

The experiments behind the blog post, beyond the comparison with the official code in [`README.md`](README.md).
All of them use the `KuramotoGNN` code of the submission (branch `kuramoto-gnn` at `ab160ff54`; `torch_geometric/` on this branch is identical), and the raw logs and results are in [`results/sherlock_A`](results/sherlock_A), [`results/sherlock_B`](results/sherlock_B), [`results/sherlock_C`](results/sherlock_C) and [`results/sherlock_D`](results/sherlock_D).

## Protocol

Unless noted, every experiment follows the protocol of blog Table 2 (shared code in [`common.py`](common.py)):
the Planetoid public split of Cora (140 / 500 / 1,000 nodes) with row-normalized features, 200 epochs of Adam (learning rate 0.01, weight decay 5e-4 on all parameters), and test accuracy at the first epoch with the best validation accuracy.
Each run seeds `random`, `numpy` and `torch` with its seed (0, 1 or 2) before building the model.
`KuramotoGNN` uses 64 hidden channels, 8 heads, K = 1, RK4 with step size 1, and dropout 0.5 on its input and on the decoder input.

Over-smoothing is measured on the decoder input at the selected epoch:

* the **Dirichlet energy**, the Rayleigh quotient tr(HᵀL̃H) / ‖H‖²_F of the symmetrically normalized Laplacian with self-loops (as used by GCN), which is scale-free and zero if all degree-scaled representations are equal;
* the **MAD**, the mean cosine distance over all pairs of nodes (Chen et al., AAAI 2020), which is zero if all representations point in the same direction.

## Environment

| Job | Node | Device | Commit | Contents |
| --- | --- | --- | --- | --- |
| A | Sherlock `sh03-17n14` | NVIDIA A30, MIG 1g.6gb slice; CPU runs single-threaded | `c08d9dee1` | GPU experiments, public split, fast ablation configurations, blog snippets, example |
| B | Sherlock `sh04-18n31` | CPU, single-threaded | `4b2f52bf4` | numerics vs. official code, slow ablation configurations |
| C | Sherlock `sh03-17n14` | A30 MIG slice | `afb390806` | diffusion control, stiffness over seeds |
| D | Sherlock (see `results/sherlock_D/status.txt`) | A30 MIG slice; CPU | `6098629ba` | synchronization at the selected epoch, figures, tests, documentation build, mypy, `torch_sparse` |

Jobs A–D use the Sherlock modules `py-pytorch/2.10.0_py314` (Python 3.14.2, PyTorch 2.10.0, CUDA 12.8), `py-scipy/1.16.3_py314` and `py-scikit-learn/1.8.0_py314`, with `numpy==2.3.5` and `torchdiffeq==0.2.5`; job D adds `py-matplotlib/3.10.8_py314` and `gcc/14.2.0`. The full package lists are in each job's `versions.log`.
The commits differ only in the experiment scripts:
* `4b2f52bf4` changes plotting only;
* `afb390806` adds the diffusion control and runs the stiffness study for each seed;
* `6098629ba` makes the synchronization study use the weights of the epoch selected by validation accuracy.

Job C also tried to build a `python:3.12` container for a clean-environment check, which failed when Apptainer's `mksquashfs` crashed (`results/sherlock_C/container_pull.log`). Its synchronization run used the weights of the last epoch and is superseded by job D.

## Public split and matched baselines

```bash
python public_split.py --model kuramoto --seeds 0 1 2 --threads 1
python public_split.py --model gcn --hidden_channels 16 --seeds 0 1 2 --threads 1
python public_split.py --model gcn --hidden_channels 64 --seeds 0 1 2 --threads 1
python public_split.py --model gat --seeds 0 1 2 --threads 1
```

| Model | Seed 0 | Seed 1 | Seed 2 | Test acc. (%), mean ± sample std |
| --- | --- | --- | --- | --- |
| GCN, 2 layers, 16 hidden | 81.7 | 82.3 | 83.2 | 82.4 ± 0.8 |
| GCN, 2 layers, 64 hidden | 83.4 | 82.3 | 81.9 | 82.5 ± 0.8 |
| GAT, 8 heads × 8 hidden (`examples/gat.py`) | 83.3 | 82.3 | 83.4 | 83.0 ± 0.6 |
| KuramotoGNN, T = 8 | 81.5 | 80.7 | 81.9 | 81.4 ± 0.6 |

CPU, single-threaded (job A).
The KuramotoGNN and 16-hidden GCN rows reproduce blog Table 2 exactly, with a different PyTorch version (2.10 instead of 2.14) on a different machine.
The GAT uses its own learning rate (0.005) and dropout (0.6), as in `examples/gat.py`, with the protocol above otherwise.

## Over-smoothing vs. integration time

```bash
python oversmoothing.py --models kuramoto --out results/oversmoothing/kuramoto.json
python oversmoothing.py --models kuramoto_omega0 --out results/oversmoothing/kuramoto_omega0.json
python oversmoothing.py --models diffusion --out results/oversmoothing/diffusion.json
python oversmoothing.py --models gcn --out results/oversmoothing/gcn.json
python plot_results.py results/oversmoothing/*.json --out results/oversmoothing/oversmoothing.png
```

`kuramoto` is the model above for T ∈ {1, 2, 4, …, 64}.
`kuramoto_omega0` sets all natural frequencies to zero, which leaves phase synchronization as the only stable behavior of the dynamics.
`diffusion` is a control: the same model with zero frequencies and the coupling sin(x_j − x_i) replaced by x_j − x_i, *i.e.*, attention-based graph diffusion (GRAND-l, Chamberlain et al., ICML 2021), with the same attention, solver and settings (`DiffusionConv` in [`common.py`](common.py)).
`gcn` stacks L ∈ {2, 4, …, 64} GCN layers with 64 hidden channels and dropout 0.5 before each.
All models except GCN get the sparse CSR adjacency matrix as input.
Mean ± sample std over 3 seeds (GPU; job A, and job C for the diffusion control):

| Model | T or L | Test acc. (%) | Dirichlet energy | MAD | s/epoch |
| --- | --- | --- | --- | --- | --- |
| KuramotoGNN | 1 | 77.1 ± 1.1 | 0.125 | 0.29 | 0.015 |
| | 2 | 80.5 ± 1.0 | 0.110 | 0.31 | 0.022 |
| | 4 | 81.7 ± 0.7 | 0.101 | 0.37 | 0.038 |
| | 8 | 81.6 ± 0.4 | 0.085 | 0.30 | 0.068 |
| | 16 | 81.5 ± 0.4 | 0.080 | 0.34 | 0.130 |
| | 32 | 81.0 ± 0.6 | 0.076 | 0.44 | 0.248 |
| | 64 | 80.9 ± 0.2 | 0.071 | 0.46 | 0.485 |
| KuramotoGNN, zero frequencies | 1 | 79.7 ± 0.4 | 0.110 | 0.26 | 0.013 |
| | 2 | 81.1 ± 0.2 | 0.117 | 0.30 | 0.021 |
| | 4 | 81.4 ± 0.4 | 0.119 | 0.32 | 0.036 |
| | 8 | 79.5 ± 1.0 | 0.094 | 0.26 | 0.065 |
| | 16 | 79.3 ± 0.5 | 0.098 | 0.34 | 0.124 |
| | 32 | 78.1 ± 1.7 | 0.095 | 0.36 | 0.243 |
| | 64 | 74.1 ± 0.8 | 0.098 | 0.41 | 0.482 |
| Diffusion (GRAND-l) | 1 | 79.7 ± 0.4 | 0.110 | 0.26 | 0.012 |
| | 2 | 81.1 ± 0.1 | 0.119 | 0.31 | 0.019 |
| | 4 | 81.8 ± 0.2 | 0.112 | 0.30 | 0.034 |
| | 8 | 79.6 ± 1.0 | 0.094 | 0.26 | 0.063 |
| | 16 | 79.6 ± 1.5 | 0.099 | 0.34 | 0.120 |
| | 32 | 77.5 ± 3.4 | 0.094 | 0.34 | 0.236 |
| | 64 | 75.5 ± 2.0 | 0.097 | 0.40 | 0.468 |
| GCN | 2 | 82.6 ± 0.1 | 0.059 | 0.20 | 0.004 |
| | 4 | 77.2 ± 1.5 | 0.021 | 0.37 | 0.006 |
| | 8 | 45.0 ± 11.9 | 0.018 | 0.31 | 0.011 |
| | 16 | 24.0 ± 4.8 | 0.042 | 0.007 | 0.021 |
| | 32 | 23.1 ± 5.8 | 0.078 | 0.04 | 0.041 |
| | 64 | 24.4 ± 7.7 | 0.083 | 0.03 | 0.081 |

* KuramotoGNN stays within one point of its best accuracy from T = 4 to T = 64, and the MAD of its representations grows with T.
* With zero natural frequencies, accuracy falls by 7 points from T = 4 to T = 64, so the frequencies matter at long integration times. This model also fits the training nodes worse at every T (training loss after 200 epochs 0.23–0.41, mean over seeds, vs. 0.06–0.16 with learned frequencies).
* The diffusion control behaves like KuramotoGNN with zero frequencies at every T (within the variation between seeds, and identical at T = 1 to the precision shown), as expected from the paper's argument that graph diffusion is the linearization of the Kuramoto model with equal frequencies near synchronization. Its accuracy falls by 6 points from T = 4 to T = 64.
* For both equal-frequency models, the loss of accuracy at long T comes with a worse fit of the training nodes (training loss 0.23–0.25 at T ≤ 4 vs. 0.40–0.43 at T = 64), while neither measure shows their representations becoming smoother (the MAD grows from 0.26 at T = 1 to 0.40–0.41 at T = 64). On Cora, long integration times without distinct frequencies thus show up as a harder optimization problem rather than as measurably smoother representations at the selected epoch.
* GCN accuracy collapses beyond 4 layers, and at 16 or more layers its representations are almost parallel (MAD ≤ 0.04). Their training loss after 200 epochs also stays at about 1.8, close to that of uniform predictions (ln 7 ≈ 1.95), so deep GCNs fail to train here as well, which these results do not separate from over-smoothing.
* The Dirichlet energy does not order the models by accuracy: deep GCNs add the same bias to all nodes in every layer, which keeps the energy of their nearly parallel representations away from zero. MAD is the more telling measure here.

## Synchronization of the trained dynamics

```bash
python synchronization.py --out_dir results/synchronization
python synchronization.py --grid_step 0.25 --out_dir results/synchronization_grid025
```

The script trains KuramotoGNN with learned and with zero natural frequencies at T = 16 (seed 0, protocol above). It keeps the weights of the epoch selected by validation accuracy, integrates the trained layer from X(0) on a time grid, and records three quantities over time, each averaged over the 64 channels:
* the **spread**, the standard deviation of the phases over nodes, relative to t = 0, which vanishes under phase synchronization;
* the **velocity spread**, the standard deviation over nodes of the phase velocities (finite differences on the grid), relative to the first interval, which vanishes under frequency synchronization;
* the **Dirichlet energy** of the phases, normalized as above.

Results (GPU, job D):

| Frequencies | Test acc. (%) | Selected epoch | Spread at T | Velocity spread at T | Dirichlet energy, t = 0 → T |
| --- | --- | --- | --- | --- | --- |
| learned | 81.1 | 18 | 11.5 | 0.70 | 0.176 → 0.077 |
| zero | 78.7 | 102 | 1.93 | 0.09 | 0.174 → 0.099 |

On the trained grid (step size 1), the final state reproduces the test accuracy of the selected epoch exactly. A 4× finer grid gives the same accuracies (81.1% and 78.7%) and spreads, and velocity spreads of 0.67 and 0.07, so it follows the trained dynamics; the blog's animation uses it.

* **Zero frequencies.** The dynamics come to rest: the velocity spread falls to 9% of its initial value. The phases do not collapse to a common value, though; their spread over all nodes roughly doubles, while neighbors align (the Dirichlet energy falls by 43%).
* **Learned frequencies.** The phases spread apart almost linearly in t, and their velocities keep 70% of their initial spread. The coupling (K = 1) is thus too weak to lock the natural frequencies, and within T = 16 the trained model does not reach the frequency synchronization sketched in blog Figure 1(b). Neighbors still align relative to the overall spread (the Dirichlet energy falls by 56%).

Jobs A and C ran an earlier version of the script, which integrated the weights of the last epoch instead of the selected one; their synchronization results are superseded.

## Solvers and cost

```bash
python solvers.py --parts layouts adjoint --cpu_threads 1 --out results/solvers/cost.json
python solvers.py --parts methods --out results/solvers/methods.json
python solvers.py --parts stiffness --out results/solvers/stiffness.json
```

**Solver and step size** (T = 8, `edge_index` input, 3 seeds, GPU, job A). NFE counts the evaluations of the vector field per forward pass of the trained model; `dopri5` uses the tolerances of the official Cora setup.

| Solver | Step size | Test acc. (%) | NFE | s/epoch |
| --- | --- | --- | --- | --- |
| Euler | 1 | 81.6 ± 0.3 | 8 | 0.012 |
| Euler | 0.5 | 81.6 ± 0.3 | 16 | 0.020 |
| Euler | 0.25 | 81.5 ± 0.3 | 32 | 0.036 |
| RK4 (default) | 1 | 81.6 ± 0.4 | 32 | 0.038 |
| RK4 | 0.5 | 81.6 ± 0.4 | 64 | 0.071 |
| `dopri5` | adaptive | 81.7 ± 0.5 | 38 | 0.084 |

With normalization over target nodes (the default), the dynamics are not stiff: all solvers reach the same accuracy, and Euler with step size 1 is three times faster than the default RK4.

**Stiffness with normalization over source nodes** (`normalize_over="source"`, the official Cora setting; Euler, 3 seeds, GPU, job C). Test accuracy (%):

| Normalization | T | Step 1 | Step 0.5 | Step 0.25 | Step 0.1 |
| --- | --- | --- | --- | --- | --- |
| softmax | 4 | 73.9 ± 0.3 | 62.5 ± 3.4 | 46.1 ± 2.3 | 77.9 ± 0.5 |
| softmax | 8 | 45.2 ± 2.4 | 43.5 ± 4.0 | 42.7 ± 5.6 | 79.8 ± 0.7 |
| squareplus | 4 | 74.7 ± 0.4 | 64.7 ± 1.1 | 46.5 ± 3.0 | 77.9 ± 0.3 |
| squareplus | 8 | 45.9 ± 3.2 | 44.0 ± 4.8 | 41.4 ± 5.2 | 79.7 ± 0.3 |

* At T = 8, Euler trains only with step size 0.1. With larger steps, no run diverges (all losses are finite), but training ends near uniform predictions (training loss 1.75–2.03 vs. 0.07) with almost parallel representations (MAD 0.01–0.11 vs. 0.28–0.35).
* At T = 4, accuracy is not monotone in the step size: step 1 trains (74–75%), steps 0.5 and 0.25 do not (46–65%), and step 0.1 does best (78%). A coarse step can thus happen to work, so a step size validated at one T does not carry over to another.
* `dopri5` handles this setting, at about ten times the cost of normalization over targets (see the ablation below).
* GPU runs are not bitwise reproducible. Seed 0 ran in both job A (`c08d9dee1`) and job C with the same code. Configurations that train agree within 0.4 points (step 0.1) and 1.6 points (T = 4, step 1), but those that fail to train differ by up to 7.9 points. The other GPU tables report means over seeds; the CPU results of Table 2 reproduce exactly.

**Input layout** (T = 8 and 32, one training step, median of 5, job A):

| Device | T | Input | s/step | Peak GPU memory (MiB) |
| --- | --- | --- | --- | --- |
| GPU | 8 | `edge_index` | 0.027 | 300 |
| GPU | 8 | CSR | 0.056 | 255 |
| GPU | 32 | `edge_index` | 0.101 | 940 |
| GPU | 32 | CSR | 0.215 | 701 |
| CPU | 8 | `edge_index` | 0.215 | – |
| CPU | 8 | CSR | 0.757 | – |

The CSR path avoids per-edge messages and uses 15–25% less GPU memory on Cora, but is two times slower on the GPU and 3.5 times slower on the CPU, where backpropagating to the values of `torch.sparse` matrices is slow.

**Adjoint backpropagation** (RK4, step size 1, CSR input, GPU, job A):

| T | Direct: s/step | Direct: peak MiB | Adjoint: s/step | Adjoint: peak MiB |
| --- | --- | --- | --- | --- |
| 8 | 0.056 | 240 | 0.077 | 126 |
| 16 | 0.111 | 388 | 0.149 | 126 |
| 32 | 0.219 | 686 | 0.294 | 126 |
| 64 | 0.436 | 1,281 | 0.583 | 126 |

Direct backpropagation stores every solver stage, so its memory grows linearly with T; the adjoint method keeps memory constant at about 35% more time per step.

## Ablation of the official settings

```bash
python ablation.py --official_src /path/to/official/src --out results/ablation/ablation.jsonl
```

`compare_official.py` compares the official options with the paper equation, which differ in five settings at once.
`ablation.py` reuses its protocol (the official Cora setup: largest connected component, 10 random splits, the official tuned hyperparameters and `dopri5`, with the same splits, initialization and dropout masks for every configuration) and changes one setting at a time from the paper equation to its official value.
Test accuracy over the 10 splits, mean ± population std as in `README.md`; Δ is the mean per-split difference from the paper equation (CPU, single-threaded; fast configurations in job A, the two with normalization over source nodes in job B):

| Configuration | Test acc. (%) | Δ (min to max) | Splits better / worse | s/run |
| --- | --- | --- | --- | --- |
| Paper equation | 81.61 ± 1.58 | – | – | 24 |
| + mean-field coupling | 81.46 ± 1.90 | −0.15 (−0.92 to +0.30) | 4 / 6 | 28 |
| + squareplus | 81.56 ± 1.58 | −0.05 (−0.71 to +0.21) | 3 / 7 | 24 |
| + clamped X(0) | 81.47 ± 1.57 | −0.14 (−0.61 to +0.30) | 3 / 7 | 24 |
| + detached Ω | 81.99 ± 1.79 | +0.38 (−1.42 to +1.22) | 7 / 3 | 23 |
| + normalization over sources | 77.08 ± 1.64 | −4.54 (−7.31 to −2.14) | 0 / 10 | 260 |
| Official options, exact coupling | 78.92 ± 1.37 | −2.69 (−4.06 to −1.11) | 0 / 10 | 264 |
| Official options (`README.md`) | 80.54 ± 1.49 | −1.07 | 0 / 10 | – |

* The paper-equation configuration reproduces `README.md` exactly on all 10 splits.
* Normalizing attention over source nodes, as the official Cora setup does, is the setting that matters: it lowers accuracy on every split, by 4.5 points on average, and makes `dopri5` take about ten times longer, since coefficients that sum to much more than one per node make the dynamics stiff.
* The other four settings change accuracy by less than 0.4 points on average when changed alone, which is within the variation between splits.
* The settings interact: with normalization over sources, mean-field coupling recovers 1.6 points (78.92 vs. 80.54).
* Mean-field coupling alone costs about 15% more time per run, so the speed difference between the two configurations in `README.md` comes from the normalization, not from the mean-field formulation.

## Validation of the submission

The PR files of every commit above are identical to `kuramoto-gnn` at `ab160ff54`, so these checks apply to the submitted code:

| Check | Job | Result |
| --- | --- | --- |
| Code blocks of the blog post (`snippet_test.py`; the installation block is skipped since it is run separately) | A | passed |
| `examples/contrib/kuramoto_gnn.py` on CUDA | A | 82.6% with `edge_index` (0.039 s/epoch), 81.9% with `--sparse` (0.068 s/epoch), 82.0% with `dopri5` (20 epochs) |
| Numerics against the official code (shared weights, eval mode) | B | logits agree to 1.6e-5, NFE 578 vs. 578, gradients to 1e-8; over 10 training epochs, training losses agree to 2.4e-7 |
| `pre-commit run --files <PR files>` on a fresh clone of `kuramoto-gnn` | B | all hooks passed |
| `mypy` with PyG's strict settings, without the override that skips `contrib`, on the two new modules | B | 9 errors, all of kinds that existing layers also have (signature overrides of `MessagePassing` hooks, untyped `**kwargs` and `reset_parameters`, union attributes narrowed by a flag) |

Not yet run in a fresh environment: the tests of the PR, the documentation build with `-W`, `mypy` as in CI, the `torch_sparse` path, and the blog's installation commands with a pip-installed PyTorch. On Sherlock, current PyTorch, NumPy and matplotlib wheels need a newer glibc than the system's 2.17 (job B), building a container failed (job C), and the compute node could not reach PyPI or GitHub in job D.
