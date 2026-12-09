# KuramotoGNN experiments

The experiments behind the blog post, beyond the comparison with the official code in [`README.md`](README.md).

**Summary.** On Cora, KuramotoGNN with its natural frequencies Ω = X(0) keeps its classification accuracy at long integration times: it stays within one point of its best accuracy from T = 4 to T = 64, while the two zero-frequency controls lose 6–7 points. Setting Ω = 0 removes both the differences between the nodes' frequencies and the input-dependent driving term, so these controls do not isolate the effect of distinct frequencies. Our measurements do not isolate over-smoothing as the cause of the controls' accuracy decline (beyond T = 8, their representations do not get smoother by our measures, while their fit to the training nodes gets worse), and the trained dynamics do not reach frequency synchronization within the measured interval (T = 16). On CiteSeer, the equal-frequency controls keep their accuracy as well as KuramotoGNN; on PubMed, they fall behind it as on Cora, by about 7 points at T = 64, again without getting smoother by our measures. GCNII, a deep GNN that PyG already has, reaches its best accuracy at 64 layers on all three datasets. Our implementation reproduces the official code's outputs, but neither reaches the Cora accuracy the paper reports (81.3% for the official code and 81.4% for our model with the paper equation, vs. 85.2% at the paper's setting, T = 12 and K = 1, under the protocol of the released code). On ogbn-arxiv, our model with the official options lands 3.9 points below the paper (65.9% vs. 69.87% at T = 8), with a different solver than the paper's; with CSR input, it does not fit into GPU memory there, since PyTorch backpropagates to the attention coefficients through a dense N × N matrix.

**Code version.** The experiments of jobs A–H ran the `KuramotoGNN` code of branch `kuramoto-gnn` at `ab160ff54`, and those of jobs J–N at `8b3c02a33`. `8b3c02a33` only adds type annotations, replaces a flag by an equivalent `isinstance` check in two places, reformats three method signatures and rewords two passages of the `KuramotoConv` docstring, so the results apply to it unchanged; job I re-ran the validation checks on it. `e0cd40a4e`, the head of `kuramoto-gnn` when these results were recorded, changes only a paragraph of the `KuramotoConv` docstring and the help text of the example's `--sparse` option (see [ogbn-arxiv](#ogbn-arxiv)); job O re-ran the validation checks on `24e49ee11`, which differs from it only in the line wrapping of that help text (see the last section). Job P ran the `KuramotoGNN` code of `e0cd40a4e` with the scripts of `kuramoto-gnn-comparison` at `8c2efe5ec`; 10 of its CiteSeer and CoauthorCS runs failed in the comparison of the training losses after both models had trained, and were rerun at `a14bb6855`, which fixes only that comparison. The raw logs and results are in [`results/sherlock_A`](results/sherlock_A), [`results/sherlock_B`](results/sherlock_B), [`results/sherlock_C`](results/sherlock_C), [`results/sherlock_D`](results/sherlock_D), [`results/sherlock_E`](results/sherlock_E), [`results/sherlock_F`](results/sherlock_F), [`results/sherlock_G`](results/sherlock_G), [`results/sherlock_H`](results/sherlock_H), [`results/sherlock_I`](results/sherlock_I), [`results/sherlock_J`](results/sherlock_J), [`results/sherlock_K`](results/sherlock_K), [`results/sherlock_L`](results/sherlock_L), [`results/sherlock_M`](results/sherlock_M), [`results/sherlock_N`](results/sherlock_N), [`results/sherlock_O`](results/sherlock_O) and [`results/sherlock_P`](results/sherlock_P).

## Protocol

Unless noted, every experiment follows the protocol of blog Figure 5 (shared code in [`common.py`](common.py)):
the Planetoid public split of Cora (140 / 500 / 1,000 nodes) with row-normalized features, 200 epochs of Adam (learning rate 0.01, weight decay 5e-4 on all parameters), and test accuracy at the first epoch with the best validation accuracy.
Each run seeds `random`, `numpy` and `torch` with its seed (0, 1 or 2) before building the model.
`KuramotoGNN` uses 64 hidden channels, 8 heads, K = 1, RK4 with step size 1, and dropout 0.5 on its input and on the decoder input.

Over-smoothing is measured on the decoder input at the selected epoch, in evaluation mode:

* the **Dirichlet energy**, the Rayleigh quotient tr(HᵀL̃H) / ‖H‖²_F of the symmetrically normalized Laplacian with self-loops (as used by GCN), which is scale-free and zero if all degree-scaled representations are equal (equal representations of nodes with different degrees do not give zero);
* the **MAD**, the mean cosine distance over all pairs of distinct nodes (Chen et al., AAAI 2020), which is zero if all representations point in the same direction, whatever their lengths.

The training loss reported below (`final_loss` in the results) is the loss of the last of the 200 epochs, in training mode (with dropout) and before that epoch's update, so it does not describe the selected epoch; the training accuracy at the selected epoch (`train` in the results) does.

## Environment

| Job | Node | Device | Commit | Contents |
| --- | --- | --- | --- | --- |
| A | Sherlock `sh03-17n14` | NVIDIA A30, MIG 1g.6gb slice; CPU runs single-threaded | `c08d9dee1` | GPU experiments, public split, fast ablation configurations, blog snippets, example |
| B | Sherlock `sh04-18n31` | CPU, single-threaded | `4b2f52bf4` | numerics vs. official code, slow ablation configurations |
| C | Sherlock `sh03-17n14` | A30 MIG slice | `afb390806` | diffusion control, step-size study over seeds |
| D | Sherlock `sh03-17n14` | A30 MIG slice | `6098629ba` | synchronization at the selected epoch, figures |
| E | Sherlock `sh04-18n31` | CPU | `c8ac8f0cf` | over-smoothing figure, tests, documentation build, installation steps of the blog |
| F | Sherlock `sh04-18n31` | CPU | `c8ac8f0cf` | `mypy`, `torch_sparse` path |
| G | Sherlock `sh04-18n31` | CPU | `c8ac8f0cf` | conditioning of the `torch_sparse` comparison |
| H | Sherlock `sh04-18n31` | CPU, 4 threads | `c8ac8f0cf` with the scripts of this directory | embeddings, blog Figures 4, 5 and 8, code blocks of the blog |
| I | Sherlock `sh04-18n32` | CPU, 4 threads | `8b3c02a33` (the PR tree of `kuramoto-gnn`) | validation of the current head: `mypy`, tests, example, documentation build, `torch_sparse` path, lint tools |
| J | Sherlock `sh03-17n14` | A30 MIG slice (1 thread) and CPU (3 threads), side by side | `3b84d330a` | `pre-commit`; the paper's Cora setting; over-smoothing on CiteSeer and PubMed with two deep baselines; WebKB; system identification |
| K | Sherlock `sh03-17n14` | A30 MIG slice (1 thread) and CPU (3 threads), side by side | `3b84d330a` | over-smoothing on PubMed (the runs job J did not finish); ogbn-arxiv baselines |
| L | Sherlock `sh03-15n01` | NVIDIA GeForce RTX 3090 (24 GB) | `3b84d330a` | ogbn-arxiv: baselines with 500 epochs, KuramotoGNN (paper equation, CSR input; out of memory) |
| M | Sherlock `gpu` partition, one batch job per step | RTX 2080 Ti (11 GB; PubMed T = 16 and 32), V100 (16 and 32 GB; PubMed T = 64, ogbn-arxiv with `edge_index`), V100 (32 GB) and RTX 3090 (ogbn-arxiv with CSR) | `3b84d330a` | over-smoothing on PubMed (seeds 1 and 2 at T = 16, T = 32 and 64); KuramotoGNN on ogbn-arxiv, seeds 0–2 |
| N | Sherlock `sh02-13n13` | Tesla V100-SXM2 (16 GB) | `3b84d330a` | memory of the `torch.sparse` backward pass ([`sparse_memory_check.py`](sparse_memory_check.py)) |
| O | Sherlock `sh02-01n28` | CPU, 4 threads | `24e49ee11`, which differs from `e0cd40a4e` only in the line wrapping of one help text of the example (see the last section) | validation of the current head, as in job I |
| P | Sherlock `normal` partition, one array task per run (two to ten runs for the stored settings); `gpu` partition, one batch job per one to five T values; smoke runs and diagnostics in `dev` sessions | CPU, 4 threads; GeForce RTX 2080 Ti (11 GB); A30 MIG 1g.6gb slice (smoke runs) | `e0cd40a4e` with the scripts at `8c2efe5ec` (10 reruns at `a14bb6855`; smoke runs also at `d53482eda`) | [remaining datasets of Table 1](#remaining-datasets-of-table-1-official-protocol) with the official protocol; [roman-empire and amazon-ratings](#heterophilous-graphs-of-table-7) |

Jobs A–E and H use the Sherlock modules `py-pytorch/2.10.0_py314` (Python 3.14.2, PyTorch 2.10.0, CUDA 12.8, built with GCC 12.4.0), `py-scipy/1.16.3_py314` and `py-scikit-learn/1.8.0_py314`, with `numpy==2.3.5` and `torchdiffeq==0.2.5`; jobs D, E and H add `py-matplotlib/3.10.8_py314`, jobs F, G, I and O use the first two modules only, and jobs J–M and P add `py-matplotlib/3.10.8_py314` and `py-pandas/2.3.3_py314` (for `ogb==1.3.6`, installed into job-local storage), and job N adds `py-pandas/2.3.3_py314` only. Full package lists are in `versions.log` for jobs A and B and in `pip_freeze.log` for jobs D and E; the `versions.log` of the other jobs records the loaded modules and the versions of the main packages (for job C only the GPU and the PyTorch version, and for job N only the GPU, with the PyTorch version in `diag.log`).
The commits differ only in the experiment scripts:
* `4b2f52bf4` changes plotting only;
* `afb390806` adds the diffusion control and runs the step-size study for each seed;
* `6098629ba` makes the synchronization study use the weights of the epoch selected by validation accuracy;
* `c8ac8f0cf` draws the bands of the over-smoothing figure over the range of seeds.

Job H ran [`embedding.py`](embedding.py) and [`plot_blog_figures.py`](plot_blog_figures.py) on top of `c8ac8f0cf`. Of the other scripts that jobs A–H ran, `public_split.py`, `solvers.py`, `synchronization.py` and `ablation.py` have changed at most in their docstrings since, while `common.py`, `oversmoothing.py`, `compare_official.py` and `plot_results.py` have been extended for the later jobs. After job H, blog Figures 4 and 8 were redrawn from its results with the final layout of the two scripts (`embedding.py --replot` and `plot_blog_figures.py`, in a one-minute step of a dev allocation); `results/sherlock_H` holds the redrawn figures.
The check scripts [`snippet_test.py`](snippet_test.py), [`sparse_tensor_check.py`](sparse_tensor_check.py) and [`sparse_conditioning_check.py`](sparse_conditioning_check.py) were added to this directory after the jobs that ran them, unchanged except for their usage lines.

Job C also tried to build a `python:3.12` container for a clean-environment check, which failed when Apptainer's `mksquashfs` crashed (`results/sherlock_C/container_pull.log`). Its synchronization run used the weights of the last epoch and is superseded by job D.
In job D, the compute node could not reach PyPI or GitHub, so the steps that install packages (tests in a fresh environment, documentation build, `mypy`, `torch_sparse`) failed; jobs E–G redo them with packages downloaded before the job (`results/sherlock_E/pip_freeze.log`).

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
The KuramotoGNN and 16-hidden GCN rows reproduce exactly the earlier runs that the blog post first reported, with a different PyTorch version (2.10 instead of 2.14) on a different machine.
Blog Figure 5 plots these runs (`plot_blog_figures.py`, job H).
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
`kuramoto_omega0` sets all natural frequencies to zero instead of Ω = X(0). This removes both the differences between the nodes' frequencies and the input-dependent driving term: without coupling, the layer returns X(T) = (1 + T) X(0) with Ω = X(0), but X(0) with Ω = 0. The control therefore tests the contribution of the frequency term Ω = X(0) as a whole, not of distinct frequencies alone; a control with equal nonzero frequencies, or with a driving term but equal frequencies, would separate the two.
`diffusion` is a control: the same model with zero frequencies and the coupling sin(x_j − x_i) replaced by x_j − x_i, *i.e.*, attention-based graph diffusion (GRAND-l, Chamberlain et al., ICML 2021), with the same attention, solver and settings (`DiffusionConv` in [`common.py`](common.py)).
`gcn` stacks L ∈ {2, 4, …, 64} GCN layers with 64 hidden channels and dropout 0.5 before each.
All models except GCN get the sparse CSR adjacency matrix as input.
Mean ± sample std over 3 seeds (GPU; job A, and job C for the diffusion control):

| Model | T or L | Test acc. (%) | Dirichlet energy | MAD | s/epoch |
| --- | --- | --- | --- | --- | --- |
| KuramotoGNN | 1 | 77.1 ± 1.1 | 0.125 | 0.28 | 0.015 |
| | 2 | 80.5 ± 1.0 | 0.110 | 0.31 | 0.022 |
| | 4 | 81.7 ± 0.7 | 0.101 | 0.37 | 0.038 |
| | 8 | 81.6 ± 0.4 | 0.085 | 0.30 | 0.068 |
| | 16 | 81.5 ± 0.4 | 0.080 | 0.34 | 0.130 |
| | 32 | 81.0 ± 0.6 | 0.076 | 0.43 | 0.248 |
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
| | 8 | 45.0 ± 11.9 | 0.018 | 0.30 | 0.011 |
| | 16 | 24.0 ± 4.8 | 0.042 | 0.007 | 0.021 |
| | 32 | 23.1 ± 5.8 | 0.078 | 0.04 | 0.041 |
| | 64 | 24.4 ± 7.7 | 0.083 | 0.03 | 0.081 |

* KuramotoGNN stays within one point of its best accuracy from T = 4 to T = 64, and the MAD of its representations is larger at T = 32 and 64 (0.43–0.46) than at T ≤ 16 (0.28–0.37).
* With zero natural frequencies, accuracy falls by 7 points from T = 4 to T = 64, so the frequency term Ω = X(0) matters at long integration times (see above for what this control removes). This model also has a higher last-epoch training loss at every T (0.23–0.40, mean over seeds, vs. 0.06–0.16 with learned frequencies) and, from T = 4 on, a lower training accuracy at the selected epoch (91.4% vs. 98.3% at T = 64; 100% for both at T ≤ 2).
* The diffusion control behaves like KuramotoGNN with zero frequencies at every T (within the variation between seeds, and identical in accuracy, Dirichlet energy and MAD at T = 1 to the precision shown), as expected from the paper's argument that graph diffusion is the linearization of the Kuramoto model with equal frequencies near synchronization. Its accuracy falls by 6 points from T = 4 to T = 64.
* For both equal-frequency models, the loss of accuracy at long T comes with a worse fit of the training nodes (last-epoch training loss 0.23–0.25 at T ≤ 4 vs. 0.40–0.43 at T = 64; training accuracy at the selected epoch 98–100% vs. 90–91%). Their Dirichlet energy falls from T = 4 to T = 8 (from 0.119 to 0.094 with zero frequencies and from 0.112 to 0.094 for diffusion), where their accuracy drops by about 2 points, but then stays at 0.094–0.099 up to T = 64 while their accuracy drops by another 4–5 points; their MAD dips at T = 8 (0.26) and is highest at T = 64 (0.40–0.41). KuramotoGNN's energy falls as well (from 0.101 at T = 4 to 0.071 at T = 64) without a loss of accuracy, so the energy does not separate the models. On Cora, the further accuracy loss of the zero-frequency models beyond T = 8 thus shows up as a harder optimization problem rather than as measurably smoother representations at the selected epoch.
* GCN accuracy collapses beyond 4 layers, and at 16 or more layers its representations are almost parallel (mean MAD 0.007–0.044, single runs up to 0.11). Their last-epoch training loss also stays at about 1.8, close to that of uniform predictions (ln 7 ≈ 1.95), so deep GCNs fail to train here as well, which these results do not separate from over-smoothing.
* The Dirichlet energy does not order the models by accuracy: deep GCNs add the same bias to all nodes in every layer, which keeps the energy of their nearly parallel representations away from zero. MAD is the more telling measure here.

## Embeddings of shallow and deep models

```bash
python embedding.py --out results/embedding
```

`embedding.py` trains three models of the over-smoothing study at a shallow and a deep setting (seed 0, `edge_index` input): GCN with 2 and 64 layers, and KuramotoGNN with zero and with learned natural frequencies at T = 4 and T = 64.
Each run keeps the weights of the epoch selected by validation accuracy (in all six runs, their test accuracy, `test_restored` in `embedding.json`, equals that of the selected epoch) and embeds the decoder input of all 2,708 nodes in two dimensions with t-SNE (scikit-learn, perplexity 30, the cosine distance that the MAD averages, PCA initialization).
Results (CPU, 4 threads, job H; blog Figure 8):

| Model | T or L | Selected epoch | Train acc. (%) | Test acc. (%) | MAD | Dirichlet energy | Last-epoch training loss | t-SNE KL divergence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GCN | 2 | 61 | 97.9 | 83.4 | 0.15 | 0.064 | 0.21 | 1.24 |
| | 64 | 199 | 22.9 | 24.3 | 0.08 | 0.201 | 1.73 | 0.52 |
| KuramotoGNN, zero frequencies | 4 | 127 | 99.3 | 80.0 | 0.32 | 0.118 | 0.24 | 0.80 |
| | 64 | 114 | 79.3 | 75.9 | 0.34 | 0.092 | 0.42 | 0.55 |
| KuramotoGNN | 4 | 165 | 100.0 | 82.2 | 0.36 | 0.100 | 0.10 | 1.12 |
| | 64 | 14 | 84.3 | 80.8 | 0.28 | 0.071 | 0.13 | 0.63 |

* The shallow models separate the classes into clusters. The 64-layer GCN places the nodes along thin filaments with the classes mixed, while both KuramotoGNN variants at T = 64 still cluster nodes by class, in line with their MAD. t-SNE preserves neighborhoods rather than distances between clusters, so the figure is qualitative.
* These runs differ from seed 0 of the over-smoothing study (GPU; CSR input for KuramotoGNN, `edge_index` for GCN) by up to 1.4 points for the models that train, since the device (with its own random dropout masks) and rounding change the training trajectory, and by 7.3 points for the 64-layer GCN (17.0% there), which fails to train in both.
* With learned frequencies at T = 64, validation accuracy peaks at epoch 14, before the model fits the training nodes (84.3% training accuracy at that epoch).

## Synchronization of the trained dynamics

```bash
python synchronization.py --out_dir results/synchronization
python synchronization.py --grid_step 0.25 --out_dir results/synchronization_grid025
```

The script trains KuramotoGNN with learned and with zero natural frequencies at T = 16 (seed 0, protocol above, CSR input). It keeps the weights of the epoch selected by validation accuracy, integrates the trained layer from X(0) on a time grid, and records three quantities over time:
* the **spread**, the standard deviation of the phases over nodes, averaged over the 64 channels and taken relative to t = 0. It uses the unwrapped phases (real numbers), so it vanishes when all phases are equal, but not when they agree only modulo 2π; it is not a circular measure of synchronization such as the order parameter;
* the **velocity spread**, the standard deviation over nodes of the phase velocities (finite differences on the grid), averaged over the channels and taken relative to the first interval, which vanishes under frequency synchronization;
* the **Dirichlet energy** of all 64 channels of the phases together, normalized as above.

Results (GPU, job D):

| Frequencies | Test acc. (%) | Selected epoch | Spread at T | Velocity spread at T | Dirichlet energy, t = 0 → T |
| --- | --- | --- | --- | --- | --- |
| learned | 81.1 | 18 | 11.5 | 0.70 | 0.176 → 0.077 |
| zero | 78.7 | 102 | 1.93 | 0.09 | 0.174 → 0.099 |

On the trained grid (step size 1), the final state reproduces the test accuracy of the selected epoch exactly. A 4× finer grid gives the same accuracies (81.1% and 78.7%) and spreads, and velocity spreads of 0.67 and 0.06, so it follows the trained dynamics; the blog's animation uses it.

* **Zero frequencies.** The dynamics come to rest: the velocity spread falls to 9% of its initial value. The phases do not collapse to a common value, though; their spread over all nodes roughly doubles, while neighbors align (the Dirichlet energy falls by 43%).
* **Learned frequencies.** The phases spread apart almost linearly in t, and their velocities keep 70% of their initial spread. The coupling (K = 1) thus does not lock the natural frequencies within T = 16, and the trained model does not reach the frequency synchronization sketched in blog Figure 1(b) within the measured interval. Neighbors still align relative to the overall spread (the Dirichlet energy falls by 56%).

Jobs A and C ran an earlier version of the script, which integrated the weights of the last epoch instead of the selected one; their synchronization results are superseded.

## Solvers and cost

```bash
python solvers.py --parts layouts adjoint --cpu_threads 1 --out results/solvers/cost.json
python solvers.py --parts methods --out results/solvers/methods.json
python solvers.py --parts stiffness --out results/solvers/stiffness.json
```

**Solver and step size** (T = 8, `edge_index` input, 3 seeds, GPU, job A; test accuracy as mean ± sample std). NFE counts the evaluations of the vector field per forward pass of the trained model; `dopri5` uses the tolerances of the official Cora setup.

| Solver | Step size | Test acc. (%) | NFE | s/epoch |
| --- | --- | --- | --- | --- |
| Euler | 1 | 81.6 ± 0.3 | 8 | 0.012 |
| Euler | 0.5 | 81.6 ± 0.3 | 16 | 0.020 |
| Euler | 0.25 | 81.5 ± 0.3 | 32 | 0.036 |
| RK4 (default) | 1 | 81.6 ± 0.4 | 32 | 0.038 |
| RK4 | 0.5 | 81.6 ± 0.4 | 64 | 0.071 |
| `dopri5` | adaptive | 81.7 ± 0.5 | 38 | 0.084 |

With normalization over target nodes (the default), the solver matters little: all solvers reach 81.5–81.7%, and Euler with step size 1 is three times faster than the default RK4.

**Step size with normalization over source nodes** (`normalize_over="source"`, the official Cora setting; part `stiffness` of `solvers.py`; Euler, 3 seeds, GPU, job C). Test accuracy (%), mean ± sample std:

| Normalization | T | Step 1 | Step 0.5 | Step 0.25 | Step 0.1 |
| --- | --- | --- | --- | --- | --- |
| softmax | 4 | 73.9 ± 0.3 | 62.5 ± 3.4 | 46.1 ± 2.3 | 77.9 ± 0.5 |
| softmax | 8 | 45.2 ± 2.4 | 43.5 ± 4.0 | 42.7 ± 5.6 | 79.8 ± 0.7 |
| squareplus | 4 | 74.7 ± 0.4 | 64.7 ± 1.1 | 46.5 ± 3.0 | 77.9 ± 0.3 |
| squareplus | 8 | 45.9 ± 3.2 | 44.0 ± 4.8 | 41.4 ± 5.2 | 79.7 ± 0.3 |

* At T = 8, Euler trains well only with step size 0.1. With larger steps, no run diverges (all losses are finite), but the models fit the training nodes poorly: the training accuracy at the selected epoch is 41–62% (95–100% with step 0.1), the last-epoch training loss stays at 1.70–2.36, close to that of uniform predictions (ln 7 ≈ 1.95; 0.05–0.08 with step 0.1), and the representations at the selected epoch are nearly parallel (MAD 0.01–0.16 vs. 0.12–0.37; all ranges over single runs).
* At T = 4, accuracy is not monotone in the step size: step 1 reaches 74–75% (100% training accuracy), steps 0.5 and 0.25 only 62.5–64.7% and 46.1–46.5% (training accuracy 87–92% and 59–68%), and step 0.1 does best (78%). A coarse step can thus happen to work, so a step size validated at one T does not carry over to another.
* `dopri5` handles this setting, at about ten times the cost of normalization over targets (see the ablation below).
* GPU runs are not bitwise reproducible. Seed 0 ran in both job A (`c08d9dee1`) and job C with the same code. Configurations that train agree within 0.4 points (step 0.1) and 1.6 points (T = 4, step 1), but those that fail to train differ by up to 7.9 points. The other GPU tables report means over seeds; the CPU runs of the public split reproduce exactly.

**Input layout** (T = 8 and 32, one training step, median of 5, job A):

| Device | T | Input | s/step | Peak GPU memory (MiB) |
| --- | --- | --- | --- | --- |
| GPU | 8 | `edge_index` | 0.027 | 300 |
| GPU | 8 | CSR | 0.056 | 255 |
| GPU | 32 | `edge_index` | 0.101 | 940 |
| GPU | 32 | CSR | 0.215 | 701 |
| CPU | 8 | `edge_index` | 0.215 | – |
| CPU | 8 | CSR | 0.757 | – |

The CSR path avoids per-edge messages and uses 15–25% less GPU memory on Cora (at T = 8 and 32), but is two times slower on the GPU and 3.5 times slower on the CPU. The backward pass of `torch.sparse.mm` forms the gradient w.r.t. the attention coefficients as a dense N × N matrix (see [ogbn-arxiv](#ogbn-arxiv)), which is small on Cora (28 MiB) but grows quadratically with the number of nodes.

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
python plot_blog_figures.py --out results/blog  # Blog Figures 4 and 5, from the results of jobs A and B
```

`compare_official.py` compares the official options with the paper equation, which differ in five settings at once.
`ablation.py` reuses its protocol (the official Cora setup: largest connected component, 10 random splits, the official tuned hyperparameters and `dopri5`, with the same splits, initialization and dropout masks for every configuration) and changes one setting at a time from the paper equation to its official value.
Test accuracy over the 10 splits, mean ± population std as in `README.md`; Δ is the mean per-split difference from the paper equation (CPU, single-threaded; fast configurations in job A, the two with normalization over source nodes in job B, on another node; s/run is the mean over the 10 runs):

| Configuration | Test acc. (%) | Δ (min to max) | Splits better / worse (equal) | s/run |
| --- | --- | --- | --- | --- |
| Paper equation | 81.61 ± 1.58 | – | – | 24 |
| + mean-field coupling | 81.46 ± 1.90 | −0.15 (−0.91 to +0.30) | 4 / 6 | 28 |
| + squareplus | 81.56 ± 1.58 | −0.05 (−0.71 to +0.20) | 1 / 1 (8) | 24 |
| + clamped X(0) | 81.47 ± 1.57 | −0.14 (−0.61 to +0.30) | 3 / 7 | 24 |
| + detached Ω | 81.99 ± 1.79 | +0.38 (−1.42 to +1.22) | 6 / 3 (1) | 23 |
| + normalization over sources | 77.08 ± 1.64 | −4.54 (−7.31 to −2.13) | 0 / 10 | 260 |
| Official options, exact coupling | 78.92 ± 1.37 | −2.69 (−4.06 to −1.12) | 0 / 10 | 264 |
| Official options (`README.md`) | 80.54 ± 1.49 | −1.08 (−3.35 to −0.10) | 0 / 10 | – |

* The paper-equation configuration reproduces `README.md` exactly on all 10 splits.
* `plot_blog_figures.py` prints the Δ, range and split counts of this table from the raw results (job H, `blog_figures.log`). An earlier version of the table gave 3 / 7 splits for squareplus and 7 / 3 for detached Ω, −1.07 for the official options, and four range ends that were off by 0.01.
* Normalizing attention over source nodes, as the official Cora setup does, gives by far the largest single-setting decrease: it lowers accuracy on every split, by 4.5 points on average, and makes `dopri5` take about ten times longer. With this setting, the coupling coefficients of a node can sum to much more than one (up to 34.8 on Cora; see the validation section below), and the step-size study above shows that Euler then trains only with much smaller steps. These results do not establish why the accuracy drops.
* The other four settings change accuracy by less than 0.4 points on average when changed alone, which is within the variation between splits.
* The settings interact: with normalization over sources, mean-field coupling recovers 1.6 points (78.92 vs. 80.54).
* Mean-field coupling alone costs about 15% more time per run (median over the 10 runs; 19% by the mean of the times, which the first two runs raise), so the speed difference between the two configurations in `README.md` comes from the normalization, not from the mean-field formulation.

## The paper's Cora setting

```bash
python compare_official.py --official_src /path/to/official/src --time 12 --coupling 1.0 \
    --first_run $run --runs 1 --skip_numerics --skip_official_options  # run = 0, ..., 9
```

The comparison above uses T = 8 and K = 0.9, since `best_params.py` stores no KuramotoGNN setting for Cora (its `time=18.29` is GRAND-l's tuned value in Table 3 of the paper, and it stores no coupling strength).
For that setting, Table 5 of the paper reports 82.77 ± 1.29%.
The paper's headline Cora number, 85.18 ± 1.3% in Table 1, is the setting T = 12 (Table 3) and K = 1 (Table 6), which Table 5 also lists (85.18 ± 1.35%).
This run repeats the comparison at that setting on the same 10 splits, for the official code and the paper equation (`--skip_official_options` leaves out the PyG model with the official options, which matches the official code at T = 8 and, like it, takes several minutes per run).
Test accuracy in %, with mean ± population std over the 10 splits (CPU, 3 threads, job J; the T = 8 column is the official model of `README.md`, run on PyTorch 2.14.1):

| Run | Split seed | Official, T = 8, K = 0.9 | Official, T = 12, K = 1 | PyG (paper equation), T = 12, K = 1 |
| --- | --- | --- | --- | --- |
| 0 | 684 | 82.03 | 83.15 | 82.34 |
| 1 | 37 | 81.83 | 82.84 | 81.62 |
| 2 | 168 | 80.51 | 80.51 | 80.41 |
| 3 | 874 | 77.36 | 78.58 | 78.68 |
| 4 | 122 | 80.00 | 80.51 | 80.10 |
| 5 | 867 | 80.91 | 81.62 | 81.62 |
| 6 | 906 | 80.41 | 80.00 | 80.91 |
| 7 | 175 | 83.05 | 82.84 | 83.96 |
| 8 | 451 | 80.30 | 81.12 | 81.93 |
| 9 | 382 | 79.19 | 81.42 | 82.34 |
| mean ± population std | | 80.56 ± 1.50 | 81.26 ± 1.37 | 81.39 ± 1.38 |

* The official code reaches 81.26% at the paper's setting, 3.9 points below the reported 85.18%. The standard error of our 10-split mean is 0.46 points (sample standard deviation / √10), but our protocol differs from the paper's (see below), so the gap is not a test of the reported number.
* At T = 8 and K = 0.9, it is 2.2 points below Table 5 of the paper.
* The paper averages "100 splits for each dataset with 20 random seeds for each split" and does not say how the splits are drawn or which hidden size it uses. We follow `run_GNN.py` (random splits with 20 labels per class and 1,500 development nodes, and 16 hidden channels: for KuramotoGNN, `run_GNN.py` replaces the 80 stored in `best_params.py` with its command-line default). We run the official code on PyTorch 2.10 here (2.14.1 for the T = 8 column) with the three `torch_sparse`/`torch_scatter` functions of its Cora path replaced (`official_compat.py`); at T = 8 and with shared weights, our independent implementation matches its logits to 1.6e-5 and its gradients to 1e-8 (see the last section).
* The paper equation and the official code agree within 1.3 points on every split (81.39 vs. 81.26% on average), at 20 s against 7 min per run.

## Over-smoothing on CiteSeer and PubMed, and two deep baselines

```bash
python oversmoothing.py --dataset Cora --models antisymmetric gcnii --out results/oversmoothing_cora/baselines.json
python oversmoothing.py --dataset CiteSeer --models $model --out results/oversmoothing_citeseer/$model.json
python oversmoothing.py --dataset PubMed --models $model --times $T --seeds $seeds --out results/oversmoothing_pubmed/$model_T$T.json
python plot_results.py results/oversmoothing_citeseer/*.json --out results/oversmoothing_citeseer/oversmoothing.png
```

The protocol of the over-smoothing study, on the Planetoid public splits of CiteSeer (120 / 500 / 1,000 nodes) and PubMed (60 / 500 / 1,000 nodes), with two deep GNNs of PyG designed against over-smoothing:
`gcnii` stacks L `GCN2Conv` layers (α = 0.1, θ = 0.5, shared weights) between linear layers (Chen et al., ICML 2020), and `antisymmetric` runs one `AntiSymmetricConv` for L iterations between linear layers (Gravina et al., ICLR 2023), both with 64 hidden channels and dropout 0.5 ([`common.py`](common.py)).
Test accuracy in %, mean ± sample std over seeds 0–2 (GPU, job J; Dirichlet energy, MAD and time per epoch are in the logs and JSON files of `results/sherlock_J`).

Cora (the four other models are in the table above):

| Model | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- |
| GCNII | 78.9 ± 1.2 | 78.7 ± 3.3 | 79.3 ± 1.0 | 79.3 ± 0.3 | 83.6 ± 0.9 | 84.3 ± 0.4 |
| Anti-Symmetric DGN | 76.8 ± 1.2 | 78.3 ± 1.2 | 79.6 ± 0.2 | 78.8 ± 0.7 | 77.6 ± 1.8 | 77.3 ± 1.2 |

CiteSeer:

| Model | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KuramotoGNN | 67.9 ± 1.3 | 68.6 ± 1.4 | 69.8 ± 0.3 | 69.7 ± 0.4 | 70.3 ± 0.7 | 70.2 ± 0.5 | 69.4 ± 1.4 |
| KuramotoGNN, zero frequencies | 69.3 ± 0.4 | 71.0 ± 0.6 | 70.4 ± 0.4 | 71.1 ± 0.8 | 71.1 ± 1.0 | 71.1 ± 0.3 | 69.6 ± 0.3 |
| Diffusion (GRAND-l) | 68.3 ± 0.9 | 71.1 ± 0.6 | 70.8 ± 0.9 | 71.1 ± 0.7 | 71.4 ± 0.8 | 71.1 ± 0.2 | 68.9 ± 0.6 |
| GCN | – | 71.4 ± 0.4 | 60.8 ± 4.6 | 38.9 ± 15.7 | 20.8 ± 1.2 | 22.6 ± 1.2 | 21.1 ± 1.8 |
| GCNII | – | 65.1 ± 1.1 | 64.6 ± 1.3 | 66.5 ± 1.4 | 68.1 ± 2.4 | 70.9 ± 0.6 | 71.1 ± 0.4 |
| Anti-Symmetric DGN | – | 67.9 ± 1.6 | 67.9 ± 2.6 | 65.4 ± 0.6 | 64.2 ± 0.6 | 63.7 ± 0.7 | 62.8 ± 1.9 |

* On Cora, GCNII improves with depth, to 84.3% at 64 layers, ahead of KuramotoGNN at any T; Table 1 of the paper reports 84.02% for GCNII on its protocol. The Anti-Symmetric DGN stays between 76.8% and 79.6%.
* On CiteSeer, all three ODE models stay within 2.5 points of their best from T = 2 to T = 64 (diffusion is 3.1 points below its best at T = 1), and learned natural frequencies give no advantage: at T = 64, 69.4% with learned frequencies, 69.6% with zero frequencies, 68.9% with diffusion. So the advantage of learned frequencies on Cora does not carry over to CiteSeer.
* GCN collapses on CiteSeer from 8 layers on (mean MAD ≤ 0.002 from 16 layers on), as on Cora.

PubMed (jobs J, K and M):

| Model | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KuramotoGNN | 78.1 ± 0.3 | 79.0 ± 0.5 | 78.6 ± 0.5 | 79.3 ± 0.2 | 79.0 ± 0.5 | 79.0 ± 0.7 | 78.9 ± 0.6 |
| KuramotoGNN, zero frequencies | 78.6 ± 0.1 | 78.8 ± 0.5 | 78.8 ± 0.4 | 76.9 ± 0.9 | 77.2 ± 1.2 | 74.0 ± 1.8 | 71.8 ± 1.3 |
| Diffusion (GRAND-l) | 78.7 ± 0.1 | 78.8 ± 0.4 | 78.7 ± 1.3 | 77.4 ± 1.5 | 77.8 ± 1.4 | 75.1 ± 2.4 | 71.7 ± 1.5 |
| GCN | – | 79.3 ± 0.4 | 76.9 ± 0.3 | 70.1 ± 3.7 | 38.7 ± 1.8 | 39.8 ± 3.3 | 40.9 ± 2.2 |
| GCNII | – | 78.3 ± 0.6 | 77.9 ± 0.6 | 76.8 ± 1.1 | 79.3 ± 0.3 | 79.3 ± 1.0 | 79.7 ± 0.1 |
| Anti-Symmetric DGN | – | 76.6 ± 0.7 | 77.9 ± 0.3 | 76.8 ± 0.7 | 77.0 ± 1.0 | 76.4 ± 1.6 | 76.7 ± 1.2 |

* On PubMed, the Cora result returns. Up to T = 4, the three ODE models are within one point of each other. From T = 8 on, KuramotoGNN stays between 78.9% and 79.3%, while zero frequencies and diffusion fall behind it, by 1.2–1.8 points at T = 16, 3.9–5.0 points at T = 32 (74.0% and 75.1%) and 7.1–7.2 points at T = 64 (71.8% and 71.7%), about as much as on Cora.
* As on Cora, the equal-frequency controls do not get smoother by our measures as they lose accuracy: from T = 16 to 64, their Dirichlet energy stays between 0.173 and 0.178 and their MAD between 0.16 and 0.27 in every run, without a trend in T (KuramotoGNN: 0.175–0.179 and 0.30–0.45). Their fit to the 60 training nodes drops less than their test accuracy: at T = 64, they reach 88–98% training accuracy (KuramotoGNN: 93–98%) but 70–73% test accuracy.
* GCN collapses on PubMed from 16 layers on (38.7–40.9%, mean MAD ≤ 0.044). GCNII reaches 79.7% at 64 layers, and the Anti-Symmetric DGN stays between 76.4% and 77.9%.
* The ODE models on PubMed ran with all seeds up to T = 8 and with seed 0 at T = 16 on the 6 GB MIG slice (jobs J and K) and the rest as separate batch jobs on larger GPUs (job M), at 1.8–1.9 s per epoch at T = 32 on an RTX 2080 Ti and 3.1–3.2 s at T = 64 on V100s.

## Heterophilic graphs (WebKB)

```bash
python other_datasets.py --dataset $dataset --out results/other_datasets/$dataset.json  # texas, wisconsin, cornell
```

[`other_datasets.py`](other_datasets.py) trains on the 10 splits of Pei et al. (ICLR 2020) that PyG's `WebKB` provides, the splits behind Table 8 of the paper.
`kuramoto_official` uses the official options and hyperparameters of `best_params.py` (on directed graphs with `edge_index` flipped, as in the official code), with `dopri5`, Adamax, gradient clipping at 5 and patience 100.
`best_params.py` stores no coupling strength for WebKB, and its integration time there (18.29) is Cora's GRAND-l value. The only active block of `file_run_many_time_heterophilic.sh` sweeps `time` ∈ {0.01, 0.005, 0.001} and `coupling_strength` ∈ {0.5, …, 0.001} on Cornell without recording the chosen values, while its commented-out blocks sweep `time` up to 0.1 on Texas, 1 on Wisconsin and 0.2 on Cornell. All three use T = 0.01 and K = 0.5, the largest values of the active block; this is our choice, and the paper does not report the values behind Table 8.
`kuramoto` and `kuramoto_omega0` switch the five equation options to the layer defaults (the paper equation), with learned and zero natural frequencies, keep the other settings of `kuramoto_official` (solver, attention size, dropout) and do not flip the edges; `mlp` and `gcn` are 2-layer baselines with the same optimizer and hidden dropout, whose settings were tuned for KuramotoGNN, not for them. `mlp` uses the same input dropout (0.5) as the KuramotoGNN variants, `gcn` none.
Test accuracy in %, mean ± population std over the 10 splits (CPU, 3 threads, job J):

| Model | Texas | Wisconsin | Cornell |
| --- | --- | --- | --- |
| Paper, Table 8 | 85.4 ± 6.2 | 87.6 ± 3.3 | 77.49 ± 3.3 |
| `kuramoto_official` | 81.08 ± 5.27 | 85.29 ± 4.41 | 73.24 ± 4.90 |
| `kuramoto` | 82.70 ± 5.95 | 83.53 ± 4.31 | 75.41 ± 3.91 |
| `kuramoto_omega0` | 83.51 ± 5.05 | 84.12 ± 4.51 | 75.95 ± 2.55 |
| `mlp` | 82.43 ± 4.72 | 85.10 ± 3.30 | 73.51 ± 4.65 |
| `gcn` | 57.84 ± 5.95 | 50.59 ± 4.37 | 40.00 ± 6.49 |

* With the official options, KuramotoGNN lands 2.3–4.3 points below the paper. That is within our standard deviation over the 10 splits, but on Cornell larger than the paper's (4.25 vs. 3.3 points), and the settings differ (T and K are our choice, one run per split).
* At T = 0.01, the phases barely move during the integration, so all KuramotoGNN variants perform like the MLP, which ignores the graph, with or without natural frequencies. GCN, which averages over neighbors, is 23–36 points worse than the other models on these heterophilic graphs (it also lacks their input dropout and uses optimizer settings tuned for KuramotoGNN).

## Remaining datasets of Table 1 (official protocol)

```bash
python compare_official.py --official_src /path/to/official/src --dataset $dataset --time $T --coupling $K $options \
    --first_run $run --runs 1 --out results/t1/${config}_run$run.json  # run = 0, ..., 9
```

[`compare_official.py`](compare_official.py) also runs the other datasets of Table 1 of the paper, with the official loader (the largest connected component, as in `data.py`), the stored hyperparameters of `best_params.py`, 16 hidden channels, and the integration time and coupling that Tables 3 and 6 of the paper give for KuramotoGNN.
Each run draws a new split with 20 labels per class and 1,500 development nodes (5,000 on CoauthorCS), as for Cora; the official `run_GNN.py` redraws the split only for Cora, CiteSeer and PubMed, and keeps the one split that `data.py` draws with seed 12345 on the other three. The paper does not say how it drew the splits of these datasets.
CiteSeer runs twice: Tables 3 and 6 give T = 5 and K = 2, but the 76.01% of Table 1 is the Table 5 entry for T = 16 and K = 0.9.

The stored settings of three datasets include options that `KuramotoGNN` does not have: Pearson-correlation attention and batch normalization after the encoder on Photo, cosine-similarity attention on PubMed, and the adjoint method on PubMed and Computers (see [below](#the-adjoint-method-in-the-official-code)).
For these, the comparison overrides them (`--attention_type scaled_dot`, `--no-batch_norm` and `--no-adjoint`), and `--official_only` trains the official model alone with its stored settings (two to ten runs per array task, with `--first_run` and `--runs`).
Test accuracy in %, mean ± population std over the 10 splits (CPU, 4 threads, job P; per-run results in `results/sherlock_P/results/t1`):

| Dataset | T, K | Overrides | Paper (Table 1) | Official, stored settings | Official | PyG (official options) | PyG (paper equation) | Max. per-run \|official − PyG (official options)\| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CiteSeer | 5, 2 | none | 76.01 ± 1.4 | (as stored) | 74.85 ± 1.43 | 74.84 ± 1.44 | 71.60 ± 1.17 | 0.32 |
| CiteSeer | 16, 0.9 | none | 76.01 ± 1.4 | (as stored) | 74.56 ± 1.24 | 74.56 ± 1.24 | 70.60 ± 1.78 | 0.00 |
| PubMed | 8, 0.9 | scaled dot-product attention, no adjoint | 80.15 ± 0.3 | 78.90 ± 1.56 | 78.98 ± 1.48 | 78.98 ± 1.48 | 77.79 ± 1.73 | 0.02 |
| CoauthorCS | 0.8, 1.8 | none | 92.35 ± 0.2 | (as stored) | 90.72 ± 0.62 | 90.92 ± 0.64 | 90.24 ± 0.78 | 0.74 |
| Computers | 1, 4 | no adjoint | 84.6 ± 0.59 | 76.34 ± 5.87 | 74.40 ± 8.17 | 74.86 ± 7.24 | 76.80 ± 6.00 | 3.66 |
| Photo | 1.5, 2 | scaled dot-product attention, no batch normalization | 93.99 ± 0.17 | 92.39 ± 1.09 | 74.25 ± 13.68 | 73.37 ± 14.49 | 67.61 ± 23.64 | 3.98 |

* On CiteSeer and PubMed, PyG with the official options reproduces the official model run for run: 25 of the 30 PubMed and CiteSeer runs (T = 5 and 16) end with the same test accuracy, and the others differ by at most 0.32 points. Both land 1.2–1.5 points below the paper (CiteSeer 74.56 ± 1.24 vs. 76.01% at the setting of Table 5; PubMed 78.98%, and 78.90% with the stored cosine attention and adjoint method, vs. 80.15%).
* CoauthorCS: the two implementations differ by up to 0.74 points on single splits (0.27 on average), since they differ from the start (see the numerics below), and their means agree within 0.2 points, 1.4–1.6 points below the paper.
* On Computers and Photo, training with scaled dot-product attention and without batch normalization is unstable: the test accuracy of the official model ranges over the splits from 57.5% to 82.6% (Computers) and from 44.6% to 90.2% (Photo), and the paper equation from 14.8% to 90.3% on Photo. The two implementations start out bitwise identical (see the numerics below) but drift apart through rounding during training (training losses within 5 × 10⁻⁷ of each other after 5 epochs, up to 0.07–0.09 apart by the end), and their test accuracies then differ by up to 4 points on single splits, while their means agree within one point.
* With its stored settings, which `KuramotoGNN` cannot express, the official model reaches 92.39 ± 1.09% on Photo, 1.6 points below the paper. On Computers, whose stored settings differ from the comparison only in the adjoint method, it reaches 76.34 ± 5.87%, 8.3 points below the paper's 84.6 ± 0.59%, with the same spread over splits (63.6–82.9%).
* Time per run (CPU, 4 threads): official, PyG (official options) and PyG (paper equation) take 13.4, 9.2 and 1.8 min per run on CiteSeer at T = 5, 19.8, 13.0 and 2.7 min at T = 16, 5.8, 4.6 and 3.7 min on PubMed, 17.1, 14.0 and 8.7 min on CoauthorCS, 10.0, 7.2 and 5.8 min on Computers, and 2.2, 1.8 and 2.4 min on Photo.

**Numerics.** Array task 0 of each comparison checks one forward and backward pass with copied weights in eval mode (as in `README.md`). On CiteSeer, PubMed, Computers and Photo, the logits agree within 10⁻⁵ (bitwise on all but CiteSeer at T = 16 and PubMed), the solvers take the same number of steps (except CiteSeer at T = 16, 656 vs. 650 function evaluations), and the parameter gradients agree within 3 × 10⁻⁸.
On CoauthorCS, the attention coefficients are bitwise identical, but the logits differ by 3.2 × 10⁻⁴ and 2.4 × 10⁻³ (max. 1.34) on two nodes (the smoke run and array task 0), at the same number of steps. In float64, or with `tol_scale = 1` in place of the stored 9,349 (rtol 9.3 × 10⁻⁶, atol 9.3 × 10⁻⁴), the difference drops to 5 × 10⁻⁷ ([`diag_logits.py`](results/sherlock_P/diag_logits.py), `results/sherlock_P/diag_coauthorcs.log`). Float32 rounding in the vector field shifts the adaptive step sizes, and with tolerances this loose, whose error norm averages over all 18,333 × 16 entries, the two solutions then differ by up to the solver error at single nodes. CiteSeer stays bitwise identical under the same changes (`diag_citeseer.log`).

### The adjoint method in the official code

With `adjoint=True`, the official `AttODEblock` integrates with `odeint_adjoint` in training and evaluation alike, and calls it without `adjoint_params`, so torchdiffeq differentiates only with respect to the parameters of the ODE function. The attention coefficients are computed before the solve (`get_attention_weights`) and stored on the ODE function as a plain tensor, so they pass no gradient back: the query and key weights receive none (their `.grad` stays `None`), and the encoder receives only the gradient through the initial state. `KuramotoConv` passes the attention coefficients to `odeint_adjoint` as adjoint parameters, so it trains them. This applies to the stored settings of PubMed, Computers and ogbn-arxiv, so the comparison above runs without the adjoint method (`compare_official.py` requires `--no-adjoint` there). The query and key weights start at 10⁻⁵, and their gradients without the adjoint method are small (at most 5.3 × 10⁻⁵ on Computers and PubMed in the numerics above, against about 2 × 10⁻² for the encoder), so the effect on accuracy is likely small; the stored-settings column measures the official model as stored.

## Heterophilous graphs of Table 7

```bash
python other_datasets.py --dataset $dataset --models mlp gcn --out results/hetero/${dataset}_base.json  # roman-empire, amazon-ratings
python other_datasets.py --dataset $dataset --models kuramoto kuramoto_omega0 --time $T --out results/hetero/${dataset}_T$T.json  # T = 1, 4, 8, 16
```

Table 7 of the paper reports 83.0 ± 0.5% (roman-empire) and 41.9 ± 0.4% (amazon-ratings) for KuramotoGNN, without its settings, and the official repository has no loader for these datasets.
[`other_datasets.py`](other_datasets.py) loads them through PyG's `HeterophilousGraphDataset` (Platonov et al., ICLR 2023; undirected, with its 10 standard splits) and trains with the setup of `examples/contrib/kuramoto_gnn.py`: 64 hidden channels, 8 heads, K = 1, RK4 with step size 1, dropout 0.5, and Adam (learning rate 0.01, weight decay 5e-4) for up to 500 epochs with patience 100, at T ∈ {1, 4, 8, 16}.
`kuramoto` and `kuramoto_omega0` use the layer defaults (the paper equation) with learned and zero natural frequencies; `mlp` and `gcn` are 2-layer baselines with the same training setup.
Test accuracy in %, mean ± population std over the 10 splits (RTX 2080 Ti GPUs, job P; per-split results in `results/sherlock_P/results/hetero`):

| Model | roman-empire | amazon-ratings |
| --- | --- | --- |
| Paper, Table 7 | 83.0 ± 0.5 | 41.9 ± 0.4 |
| `kuramoto`, T = 1 | 69.40 ± 0.43 | 40.80 ± 0.34 |
| `kuramoto`, T = 4 | 67.68 ± 0.38 | 43.42 ± 0.58 |
| `kuramoto`, T = 8 | 66.58 ± 0.51 | 44.75 ± 0.54 |
| `kuramoto`, T = 16 | 65.74 ± 0.50 | 44.12 ± 0.49 |
| `kuramoto_omega0`, T = 1 | 68.12 ± 0.38 | 40.81 ± 0.37 |
| `kuramoto_omega0`, T = 4 | 62.80 ± 0.33 | 42.67 ± 0.25 |
| `kuramoto_omega0`, T = 8 | 58.76 ± 0.29 | 42.77 ± 0.26 |
| `kuramoto_omega0`, T = 16 | 54.17 ± 1.00 | 42.78 ± 0.37 |
| `mlp` | 64.76 ± 0.38 | 38.78 ± 0.36 |
| `gcn` | 50.27 ± 0.39 | 43.42 ± 0.34 |

* On roman-empire, KuramotoGNN loses 3.7 points from T = 1 to T = 16 and stays above the MLP throughout, while with zero natural frequencies it loses 14.0 points and falls below the MLP from T = 4 on: as on Cora and PubMed, the frequency term Ω = X(0) matters at long integration times (see [Over-smoothing vs. integration time](#over-smoothing-vs-integration-time) for what this control removes). Both stay far below the 83.0% of the paper, whose settings we do not know; at T = 16, every run trains for all 500 epochs without stopping early.
* On amazon-ratings, KuramotoGNN gains accuracy with T up to T = 8 (44.75%, 2.9 points above the paper and 1.3 above GCN), and zero natural frequencies cost 2.0 points at T = 8. At T = 16, it stays at 44.12%, 1.3 points above zero natural frequencies.
* The 2-layer GCN, which averages over neighbors, is 14.5 points below the MLP on roman-empire and 4.6 points above it on amazon-ratings.
* Peak GPU memory of KuramotoGNN grows roughly linearly with T, since the RK4 steps are backpropagated directly: 0.4, 0.9, 1.6 and 2.9 GiB on roman-empire at T = 1, 4, 8 and 16 (0.8, 2.0, 3.6 and 6.8 GiB on amazon-ratings), at 0.017–0.36 s per epoch.

## ogbn-arxiv

```bash
python other_datasets.py --dataset ogbn-arxiv --models $model --seeds 0 1 2 --epochs 500 --out results/other_datasets/ogbn_arxiv_${model}_e500.json  # mlp, gcn
python other_datasets.py --dataset ogbn-arxiv --models $model --seeds $seed --time 8 --out results/other_datasets/ogbn_arxiv_${model}_T8_edge_seed$seed.json  # kuramoto_official, kuramoto
python sparse_memory_check.py data
```

On ogbn-arxiv, [`other_datasets.py`](other_datasets.py) uses the official split and the hyperparameters of `best_params.py` (64 hidden channels, Adam, 100 epochs), with `dopri5` and the adjoint method (RK4 backward), as stored there, and K = 0.9, the largest coupling that `run_ogb.sh` sweeps. Table 9 of the paper reports 69.87 ± 0.2% for KuramotoGNN at T = 8, with "the Euler fixed step solver with step size 0.1". The released scripts would run differently again: for KuramotoGNN, `run_GNN.py` replaces the stored hidden size with its command-line default (16), `run_ogb.sh` sweeps T ∈ {3.5, 3.68, 3.7, 4, 4.6}, and the official loop runs 99 epochs (`range(1, epochs)`).

* The 2-layer MLP and GCN baselines with the same hidden width and dropout reach 52.87 ± 0.05% and 68.59 ± 0.07% test accuracy (mean ± sample std) with 500 epochs (seeds 0–2, RTX 3090, job L), and 48.19% and 60.60% with 100 epochs (seed 0, CPU, job K). The OGB paper (Hu et al., NeurIPS 2020) reports 55.50% and 71.74% for its larger 3-layer MLP and GCN (256 channels, 500 epochs).
* With CSR input, KuramotoGNN ran out of memory on every GPU we tried: with the official options on the 6 GB MIG slice (job K), a 24 GB RTX 3090 and 32 GB V100 GPUs (job M), and with the paper equation on the RTX 3090 (job L). Job N ([`sparse_memory_check.py`](sparse_memory_check.py), `results/sherlock_N/diag.log`) found the cause. When the values of a `torch.sparse` matrix require gradients, as the attention coefficients do, the backward pass of `torch.sparse.mm` in PyTorch 2.10 forms their gradient as a dense N × N matrix, for CSR and COO matrices alike; on ogbn-arxiv (N = 169,343), it asks for 106.8 GiB. On random graphs with ogbn-arxiv's mean degree, the peak memory of one product and its backward pass grows from 1.9 GiB at N = 19,717 (the size of PubMed) to 11.8 GiB at N = 50,000. At N = 169,343, the gradient w.r.t. the dense input alone needs 0.7 GiB, and a value gradient computed as a sampled dense-dense product (`torch.sparse.sampled_addmm`) 0.9 GiB, matching the edge-wise gradient to 8 × 10⁻⁶ (checked on the first 1,000 edges). The `edge_index` input avoids the dense gradient (7.4 GiB for the edge-wise product at the same size), so `other_datasets.py` now passes `edge_index` to KuramotoGNN on ogbn-arxiv as well. The CSR results on Cora, CiteSeer and PubMed are unaffected apart from their time and memory: the dense gradient is masked to the edges of the graph, and the gradients of CSR and `edge_index` inputs agree in float64 (`sparse_tensor_check.py`, see the last section).
* With `edge_index` input, KuramotoGNN with the official options reaches 65.93 ± 0.97% test accuracy (mean ± sample std) at T = 8 (seeds 0–2, V100 GPUs, job M; 9.5 GiB peak GPU memory and 3.0 s per epoch), 3.9 points below the 69.87% of Table 9 and below our 2-layer GCN with 500 epochs (with 100 epochs, the GCN reaches 60.60% on seed 0). Its training, validation and test accuracies lie within about one point of each other, and its best validation accuracy comes at epoch 97–100 of 100, so it underfits within the official training budget. Part of the gap may come from the solver (see above) and from the official settings that `KuramotoGNN` does not have (batch normalization after the encoder, query and key weights initialized to 10⁻⁵, and ODE early stopping up to 3T; each result records them, along with a limit on the number of function evaluations).
* With the paper equation (the layer defaults), KuramotoGNN reaches 66.91 ± 0.49% (seeds 0–2, V100, job M; 5.4 GiB peak GPU memory and 2.6 s per epoch), one point above the official options, again with its best validation accuracy at epoch 98–100.

## `KuramotoConv` as a Kuramoto simulator

```bash
python system_identification.py --out results/sysid/system_identification.json --fig results/sysid/system_identification.png
```

With `attention=False`, `KuramotoConv` integrates the classical Kuramoto model dx_i/dt = ω_i + Σ_j a_ij sin(x_j − x_i) with the given edge weights a_ij, and gradients flow through the solver to the weights, the frequencies and the initial phases.
[`system_identification.py`](system_identification.py) uses it as a differentiable simulator (RK4, float64, CPU, 46 s in job J), with natural frequencies drawn from a standard normal distribution. The observed trajectories are simulated with the same model and solver that is then fitted, so the fits below show recovery under matched conditions, without held-out trajectories:

* **Synchronization transition.** The order parameter r = |mean_j exp(i x_j)|, averaged over the second half of a run to t = 40, rises from 0.058 at K = 0 to 0.998 at K = 2 on an Erdős–Rényi graph (200 nodes, 1,037 edges), first exceeding 0.5 at K = 0.2 on the grid of K values (0.215 at K = 0.15, 0.738 at K = 0.2). On KarateClub (34 nodes, 78 edges), it rises from 0.219 to 0.960 and first exceeds 0.5 at K = 0.5 (0.460 at K = 0.4, 0.507 at K = 0.5).
* **Coupling strength.** From the initial phases and 10 later observations (every 0.2 time units) of 3 trajectories on KarateClub with K* = 0.5 and known natural frequencies, 80 Adam steps from K = 0.1 recover K = 0.489 (2.2% error). With Gaussian noise added to the initial and the observed phases (one noise draw, scaled to each standard deviation, and one seed), the estimates were lower in this run: 0.470, 0.455 and 0.435 at standard deviations 0.05, 0.1 and 0.2 (6.1%, 9.0% and 12.9% error).
* **Edge weights.** From 16 trajectories with 5 observations each and known natural frequencies, 200 Adam steps recover all 78 edge weights of KarateClub (softplus parametrization, tied across both directions of an edge) with correlation 0.99999 and relative L2 error 0.14%.

## Validation of the submission

Jobs A–H checked the PR files at `ab160ff54`, which jobs A–H ran (jobs J–N ran `8b3c02a33`). Job I checked `8b3c02a33`, which annotates the two new modules for strict `mypy`, and job O checked `24e49ee11`, which differs from `e0cd40a4e` only in the line wrapping of the help text of the example's `--sparse` option (`e0cd40a4e` rewords a paragraph of the `KuramotoConv` docstring and that help text; see Code version):

| Check | Job | Result |
| --- | --- | --- |
| Code blocks of the blog post ([`snippet_test.py`](snippet_test.py); the installation block is skipped since it is run separately) | A | passed |
| The same check on the revised blog post, which adds the line `pip install scipy` to the installation block and a code block (`dopri5` with the adjoint, the `omega` argument, `attention=False` on a CSR matrix) | H | passed, on the revision of the blog at that time; the blog has been revised since, and its code blocks have not been checked again |
| `examples/contrib/kuramoto_gnn.py` on CUDA | A | 82.6% with `edge_index` (0.039 s/epoch), 81.9% with `--sparse` (0.068 s/epoch), 82.0% with `dopri5` (20 epochs) |
| Numerics against the official code (shared weights, eval mode) | B | logits agree to 1.6e-5, NFE 578 vs. 578, gradients to 1e-8; over 9 training epochs (`--epochs 10`; like `run_GNN.py`, the loop runs `range(1, epochs)`), training losses agree to 2.4e-7 |
| `pre-commit run --files <PR files>` on a fresh clone of `kuramoto-gnn` | B | all hooks passed |
| `mypy` with PyG's strict settings, without the override that skips `contrib`, on the two new modules | B | 9 errors, all of kinds that existing layers also have (signature overrides of `MessagePassing` hooks, untyped `**kwargs` and `reset_parameters`, union attributes narrowed by a flag) |
| Tests of the PR with `FULL_TEST=1`, as in CI | E | 45 passed; the 1,165 warnings are all one Python 3.14 `DeprecationWarning` from `torch_geometric/inspector.py`, outside the PR |
| Documentation build with `-W --keep-going`, for the PR tree and for the PyG commit it is based on (`ea2c5f62d`) | E | the same 14 warnings in both trees, none in the PR's files; `KuramotoConv` and `KuramotoGNN` are documented in `modules/contrib.html` |
| Installation steps of the blog post in a fresh venv, from the `kuramoto-gnn` tree | E | `pip install -e .` installs PyG; the example then fails while reading Cora (`No module named 'scipy'`), runs without `torchdiffeq` once SciPy is available (5 epochs), and reaches 80.2% after `pip install torchdiffeq` (200 epochs, 0.16 s/epoch on 4 CPU threads) |
| `mypy` as in `linting.yml` (the whole package, with PyG's settings), for the PR tree and for its base | F | the same 9 errors in both trees, all in modules that the PR does not touch (6 unused `type: ignore` comments and 3 errors in `link_pred.py` and `molecule_gpt_dataset.py`, which depend on the environment: mypy 2.4.1, Python 3.14, optional packages not installed); none from the PR |
| `mypy` with PyG's strict settings on the two new modules | F | the same 9 errors as in job B |
| Tests of the PR with `torch_sparse` | F | `WITH_TORCH_SPARSE` is true, so the `SparseTensor` branches of 4 tests run; 45 passed |
| `sparse_tensor_check.py`: `SparseTensor` and `torch.sparse` CSR inputs vs. `edge_index` inputs on Cora in float64, and 50 epochs of training | F | 4 of 9 comparisons agree to 6e-17 in logits and 5e-16 in relative gradients (attention normalized over target nodes); the other 5 differ by 2e-9 to 2e-6 and miss the script's threshold of 1e-10 (explained by job G); training (float32, `SparseTensor` vs. `edge_index`) reaches 81.5% with both inputs |
| `sparse_conditioning_check.py`: the configurations of `sparse_tensor_check.py` with other solver settings | G | see below |
| `mypy` with PyG's strict settings on the two new modules (including `warn_unused_ignores`), with and without `torch_sparse` installed | I | no issues in both cases. Of the 9 errors of jobs B and F, `8b3c02a33` fixes 6 with annotations and `isinstance` narrowing; the other 3 are signature overrides of `edge_update`, `message` and `message_and_aggregate`, which `MessagePassing` inspects to collect their arguments, so they differ from the base class by design and carry a targeted `# type: ignore[override]` with a comment |
| `mypy` as in `linting.yml`, for the PR tree and for its base | I | the same 9 errors in both trees as in job F, none from the PR |
| Tests of the PR with `FULL_TEST=1`, without and with `torch_sparse` | I | 45 passed in both cases |
| `examples/contrib/kuramoto_gnn.py`, 5 epochs on CPU | I | runs with `edge_index` (76.3% after 5 epochs) and with `--sparse` (76.4%) |
| Documentation build with `-W --keep-going`, for the PR tree and for its base | I | the same 14 warnings in both trees as in job E (see the compromises below), none in the PR's files; `KuramotoConv` and `KuramotoGNN` are documented in `modules/contrib.html` |
| `sparse_tensor_check.py` and `sparse_conditioning_check.py` | I | the same results as in jobs F and G |
| The hook tools of `.pre-commit-config.yaml` from offline wheels, with the hooks' versions, on the Python files of the PR | I | `yapf`, `flake8`, `ruff`, `autoflake` and `sphinx-lint` pass; the step meant to run `pyupgrade` and the fixers of `pre-commit-hooks` failed to start (exit 129), so those hooks ran only in the `pre-commit` runs of jobs B and J. `isort` reports the import order of `torch_geometric/contrib/nn/models/__init__.py`, a false positive: PyG's `[tool.isort]` skips `__init__.py`, and the `isort` hook applies that skip to named files with `--filter-files`, which this call lacked. `pre-commit` itself could not run, since the node's `git` (1.8) is too old |
| `pre-commit run --files <PR files>` with the hooks of `.pre-commit-config.yaml`, in a git repository of the PR tree at `8b3c02a33` (with the `git/2.45.1` module) | J | all hooks passed, including `isort`, and no file changed |
| The checks of job I on `24e49ee11`, the current head before its yapf formatting: `mypy` as in `linting.yml` and with strict settings, the tests with and without `torch_sparse`, the example, the documentation build, `sparse_tensor_check.py`, `sparse_conditioning_check.py` and the hook tools from offline wheels | O | the same results as in job I (the same 9 `mypy` errors in both trees, none from the PR; 45 tests passed twice; the same 14 documentation warnings in both trees; the sparse comparisons themselves differ from job I only in the last digits, while the perturbed-input `edge_index` controls vary more, one gradient difference from 1e-9 to 9e-12), except that `yapf` asked to wrap the new help text of the example's `--sparse` option differently. `e0cd40a4e` applies `yapf`'s formatting; `yapf` 0.43.0, run from the same wheel on a local machine, then passes on both changed files and reports the old formatting as job O did |

The comparisons of sparse and `edge_index` inputs fall into two groups:
* **Supported setting, stable step size.** With the default attention (normalized over target nodes, so the coefficients of each node sum to one) and RK4 with step size 1, the 4 comparisons agree to 6e-17 in logits and 5e-16 in relative gradients, and 50 epochs of training (in float32) reach the same accuracy with `SparseTensor` and `edge_index` inputs. The unit tests check the agreement of sparse and `edge_index` inputs in float32, with step sizes 0.1 to 1 and tolerances 1e-6 and 1e-5, also with normalization over source nodes and with edge weights.
* **Deliberately ill-conditioned stress cases.** The other 5 comparisons combine coefficient sums far above one with the same coarse step size. They probe the sensitivity of the integration rather than a recommended setting, and are analyzed below.

The 5 comparisons that miss the threshold are those where the coupling coefficients of a node sum to much more than one: up to 34.8 with attention normalized over source nodes, and 87.6 with the random edge weights (1.0 with attention normalized over target nodes). For sparse inputs, `KuramotoConv` computes the sum of a_ij sin(x_j − x_i) as cos(x_i) Σ_j a_ij sin(x_j) − sin(x_i) Σ_j a_ij cos(x_j), so its rounding differs from that of `edge_index` inputs. RK4 with step size 1 amplifies such differences when the coefficient sums are large, and with a small step size they vanish (as Euler needs small steps in the step-size study above). Job G shows this for the 3 configurations behind these 5 comparisons (random edge weights are compared with `SparseTensor` input only; largest difference to `edge_index` inputs, logits / relative gradients):

| Configuration | One evaluation of the vector field | RK4, step 1 (as in `sparse_tensor_check.py`) | RK4, step 0.02 | `edge_index` inputs, input perturbed by 1e-15 (relative), RK4 step 1 |
| --- | --- | --- | --- | --- |
| attention over sources | 2e-16 / 3e-16 | 2e-9 / 1e-9 | 6e-17 / 7e-16 | 9e-10 / 3e-10 |
| attention over sources, mean-field | 2e-15 / 6e-16 | 2e-9 / 6e-10 | 2e-16 / 2e-16 | 5e-9 / 1e-9 |
| random edge weights | 6e-16 / 3e-16 | 2e-6 / 4e-8 | 3e-17 / 5e-16 | 2e-6 / 2e-7 |

`SparseTensor` and CSR inputs give the same differences. A single evaluation, and the integration with a small step size, agree to rounding. With step size 1, `edge_index` inputs change as much under a perturbation of a few units in the last place as the sparse inputs differ from them. The differences are therefore the conditioning of the integration, not an error of the sparse code path.

Compromises, all forced by Sherlock (glibc 2.17, and no outbound network in job D):
* PyTorch and SciPy come from Sherlock's modules rather than from pip, also in the fresh venv of the installation check, where the module SciPy stands in for `pip install scipy`. Every other package is installed by pip, offline from wheels downloaded before the job, except for `pre-commit`, which jobs B, I and O installed from PyPI and which in jobs B and J also downloaded its hook environments from GitHub.
* `torch_scatter` and `torch_sparse` are built from source (CPU only; commits in `results/sherlock_F/versions.log`), since PyG's wheels need glibc 2.32. CI installs PyG's wheels instead.
* `mypy` runs with a copy of `pyproject.toml` without `install_types` and `non_interactive`, which require `mypy` to download stubs; the stubs come from the wheels instead (`types-requests`). Otherwise the settings are those of CI.
* The documentation build uses Python 3.14 and Sphinx 9.2.0 rather than CI's Python 3.10 and Sphinx 5.1.1 (which Python 3.13 and later cannot run), and a stand-in for `nbsphinx`, which needs `pyzmq` (no wheel for this platform). The stand-in only registers the configuration value that `conf.py` sets, so the tutorials' `nbgallery` directive is unknown (4 errors) and 8 of the tutorials it lists are outside any toctree (8 warnings). The other 2 warnings come from building in parallel (`-j 4`), which CI does not do. A build without warnings therefore has to wait for CI.
