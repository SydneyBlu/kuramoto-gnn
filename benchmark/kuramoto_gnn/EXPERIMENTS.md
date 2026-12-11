# KuramotoGNN experiments

The experiments behind the blog post, beyond the comparison with the official code in [`README.md`](README.md).

**Summary.** The results support claims of three kinds, which we keep apart, plus an application on synthetic data.
* **Implementation agreement.** With the official options and shared weights, `KuramotoConv` reproduces the official code's logits to 1.6 × 10⁻⁵ (1.5 × 10⁻⁵ in run 0 of the README's 10-split comparison, on PyTorch 2.14.1, [`results/run0.log`](results/run0.log)) and its gradients to 10⁻⁸, and from the same initialization the training losses of 9 epochs agree to 2.4 × 10⁻⁷ (job B, one split). Trained on the same 10 Cora splits with the official options, the two codes are equivalent within ±1 point (paired TOST, p = 4 × 10⁻⁹). On CiteSeer and PubMed (job P), 25 of the 30 runs end with the same test accuracy in both codes and the others differ by at most 0.32 points; on CoauthorCS, Computers and Photo, float32 rounding makes single runs differ by up to 0.74 points (CoauthorCS) and 4 points (Computers and Photo), while the means agree within one point. This shows that our layer computes what the official code computes, not that either reproduces the paper.
* **Reproduction of the paper's accuracy.** Neither code reaches the Cora accuracy the paper reports (81.3% for the official code and 81.4% for our model with the paper equation, vs. 85.2% at the paper's setting, T = 12 and K = 1, under the protocol of the released code). On the other datasets of Table 1, with the official protocol (job P), the official code and our model with the official options land 1.2–1.6 points below the paper on CiteSeer, PubMed and CoauthorCS (CiteSeer 74.56% vs. 76.01% at the setting of Table 5), and our model with the paper equation 2.1–5.4 points below. With its stored settings, the official model lands 1.6 points below on Photo (92.39%, with options that `KuramotoGNN` lacks) and 8.3 points below on Computers (76.34%, with the official adjoint method, which does not train the attention's query and key weights). On the heterophilous graphs of Table 7, whose settings the paper does not give, our KuramotoGNN reaches 69.4% on roman-empire (T = 1; paper: 83.0%) and 44.75% on amazon-ratings (T = 8; paper: 41.9%), the best of T = 1, 4, 8 and 16 by test accuracy. On WebKB, the official options land 2.3–4.3 points below Table 8, gaps of 1.6–2.6 standard errors that 10 splits cannot resolve. On ogbn-arxiv, with the 100 epochs stored in the official configuration, the official options land 3.9 points below Table 9 (65.9% vs. 69.87% at T = 8). The paper's Euler solver does not close this gap (66.6% vs. 66.9% with `dopri5`, for the paper equation), but a longer training budget does: with 500 epochs, the paper equation reaches 70.0 ± 0.2%.
* **Mechanism.** On Cora, KuramotoGNN with its natural frequencies Ω = X(0) keeps its classification accuracy at long integration times: it stays within one point of its best accuracy from T = 4 to T = 64, while the two zero-frequency controls lose 6–7 points (in a rerun on another GPU, job R, KuramotoGNN loses 1.6 points from its best at T = 8, and the controls 4.9 and 6.7 points). Setting Ω = 0 removes both the differences between the nodes' frequencies and the input-dependent driving term, so these controls do not isolate the effect of distinct frequencies. Further controls (job R, 3 seeds) separate the two: graph diffusion driven by the same term, dx_i/dt = x_i(0) + Σ_j a_ij (x_j − x_i), matches KuramotoGNN within 0.4, 0.7 and 0.3 points at every T on Cora, CiteSeer and PubMed, in runs paired by seed, while Ω = X(0) permuted over the nodes costs 3.7–34 points. On Cora, and on PubMed at T = 64, where the zero-frequency controls lose accuracy, these controls support an explanation of the accuracy at long T by the re-injection of each node's own initial features, which the linear coupling provides as well, rather than by the sine coupling or by distinct frequencies as such; with 3 paired seeds, they do not establish it as the only cause. Our measurements do not isolate over-smoothing as the cause of the controls' accuracy decline (beyond T = 8, their representations do not get smoother by our measures, while their fit to the training nodes gets worse), and the trained dynamics do not reach frequency synchronization within the measured interval (T = 16). On CiteSeer, the equal-frequency controls keep their accuracy as well as KuramotoGNN; on PubMed, they fall behind it as on Cora, by about 7 points at T = 64 (in the rerun of job R, not before T = 64), again without getting smoother by our measures. On roman-empire, the zero-frequency control loses 13.9 points from T = 1 to T = 16, against 3.7 points for KuramotoGNN; on amazon-ratings, zero natural frequencies cost 1.3–2.0 points at T = 8 and 16. GCNII, a deep GNN that PyG already has, reaches its best accuracy at 64 layers on all three citation networks. On WebKB, no integration time makes KuramotoGNN significantly better than an MLP, which ignores the graph.
* **Simulator (synthetic).** With `attention=False`, `KuramotoConv` is a differentiable Kuramoto simulator. On trajectories from an independent solver, with unseen initial phases, 5 seeds and three graph families, fitting through it recovers the coupling strength much better than a least-squares regression under noise (1.4% vs. 16.3% error at the largest noise level) and the edge weights somewhat better, but beyond the training time span it does not predict the held-out trajectories significantly better than the regression. In the separate demonstration with matched simulator and model, 30 seeds (job R) give noise-free estimates of the coupling strength within 2.2% of the true value, and noise mainly widens their spread. All of these data are simulated from the Kuramoto model.

With CSR input, KuramotoGNN does not fit into GPU memory on ogbn-arxiv, since PyTorch backpropagates to the attention coefficients through a dense N × N matrix.

**Code version.** The experiments of jobs A–H ran the `KuramotoGNN` code of branch `kuramoto-gnn` at `ab160ff54`, and those of jobs J–N at `8b3c02a33`. `8b3c02a33` only adds type annotations, replaces a flag by an equivalent `isinstance` check in two places, reformats three method signatures and rewords two passages of the `KuramotoConv` docstring, so the results apply to it unchanged; job I re-ran the validation checks on it. `e0cd40a4e`, the head of `kuramoto-gnn` until job Q, changes only a paragraph of the `KuramotoConv` docstring and the help text of the example's `--sparse` option (see [ogbn-arxiv](#ogbn-arxiv)); job O re-ran the validation checks on `24e49ee11`, which differs from it only in the line wrapping of that help text (see the last section). Job P ran the `KuramotoGNN` code of `e0cd40a4e` with the scripts of `kuramoto-gnn-comparison` at `8c2efe5ec`; 10 of its CiteSeer and CoauthorCS runs failed in the comparison of the training losses after both models had trained, and were rerun at `a14bb6855`, which fixes only that comparison. Job Q ran its experiments on the `KuramotoGNN` code of `e0cd40a4e`, with the scripts of `7f9016e56` (WebKB), `d53482eda` (ogbn-arxiv; it adds the `--adjoint_method` and `--adjoint_step_size` options to `other_datasets.py`) and `8c2efe5ec` with [`trajectory_prediction.py`](trajectory_prediction.py) as committed here (held-out prediction). Job Q also validated `4fe7a74ed`, which adds argument checks to `KuramotoConv`, a test of the shortened last step and docstring corrections, and job Q2 `08ad2b28d`, the head of `kuramoto-gnn` before `8145167d1`. Between the two, `b581d4d16` evaluates the squareplus normalization in a form that does not cancel for scores far below the maximum score and the mean-field magnitude exactly at r = 0, makes `KuramotoGNN.reset_parameters` reset a learnable activation, and corrects docstrings; its commit message states that results are unchanged for ordinary scores and wherever r ≥ 10⁻⁶. Job R ran the [frequency controls](#frequency-controls) on the `KuramotoGNN` code of `e0cd40a4e`, with the scripts committed here, the coupling fit of system identification at `a14bb6855`, and the code blocks of the blog and its example on `08ad2b28d`. Job S, the [controlled study](study/PROTOCOL.md), ran on `8145167d1`, which this branch now contains. On top of `08ad2b28d`, it adds an optional `batch` vector that shifts the squareplus scores per graph (without it, results are unchanged), and it uses edge weights only with `attention=False`: with attention, an `edge_weight` now raises an error where it used to replace the attention coefficients, and no script here passes one. It also casts edge weights and sparse values to the dtype of `x` and rejects a non-finite `time` or `step_size`. We did not rerun the other experiments on these commits. Job T reran the K = 4 point of job S's coupling sweep at smaller step sizes, with the same code and harness (see [`results/sherlock_T`](results/sherlock_T/README.md)). Job V checked the code blocks, the example and the installation block of the final blog post against `8145167d1`, the PR head before its CHANGELOG-only commit `0ce779764` (see the last section). Job W validated `44530c8e7`, which adds shape checks for `x`, `omega` and `edge_weight` and a `--seed` option of the example to `0ce779764`, and checked the code blocks of the blog post at `987415195` against it ([`results/sherlock_W`](results/sherlock_W/README.md)). Job Z validated `25e47d72c`, which adds to `44530c8e7` the merging of duplicate edges, further argument checks, `return_attention_weights`, squareplus in reduced precision, a CI workflow and the oscillator example `examples/contrib/kuramoto_oscillators.py`; on CPU and on an A30 GPU slice. It also ran PyG's test suite on the PR tree and its base, and checked the blog post at `d569a28fb` and its tutorial notebook against `25e47d72c` ([`results/sherlock_Z`](results/sherlock_Z/README.md)). Job Z2 validated `cc5a7d466`, which adds to `25e47d72c` float32 attention scores for float16 and bfloat16 inputs, docstring corrections, narrower triggers of the CI workflow and a fix of the oscillator example's last print; on CPU and on an A30 GPU slice. It also checked the blog post at `a70c86b86`, which installs the `kuramoto-gnn` branch instead of a pinned commit, against `cc5a7d466` ([`results/sherlock_Z2`](results/sherlock_Z2/README.md)). The merging of duplicate edges itself changes no result here, since the experiments' graphs have no duplicate edges (job Z), and no script uses reduced precision or `return_attention_weights`. Two of these commits can change earlier runs by floating-point rounding: `f2f65d0f9` also sorts edge lists that are not sorted by source node, and `01cc84794` evaluates squareplus in a mathematically equal form. The applicability table of [`SUBMISSION.md`](SUBMISSION.md) lists the runs they affect. Job Z3 validated `d6a2db7da`, and job Z3b `328874e26` (r8); on CPU and on an A30 GPU slice. Together they add to `cc5a7d466` casts of edge weights and sparse COO values to the dtype of `x` before duplicates are merged, zero gradients on graphs without nodes or edges, attention coefficients that stay float32 under `torch.autocast` on any device and then take the dtype of `x`, keyword-only `omega` and `return_attention_weights` in `KuramotoConv.forward`, further argument checks, a copy of `solver_kwargs` and docstring corrections. Job Z3b also checked the blog post at `4f2d7b797` against `328874e26` ([`results/sherlock_Z3`](results/sherlock_Z3/README.md), [`results/sherlock_Z3b`](results/sherlock_Z3b/README.md)). None of these commits changes a number reported here. The casts and the autocast change affect only non-default paths (edge weights or sparse values of a dtype other than that of `x` together with duplicate edges, graphs without nodes or edges, and `torch.autocast`), which no experiment uses; every script passes `omega` by keyword; and the other changes add checks of invalid settings, a defensive copy, a shorter `repr` and docstrings. Job Z4 validated `bf0110fdf` (r9) in the same way. It changes only docstrings in the two modules (with docstrings removed, their abstract syntax trees equal those of `328874e26`), adds the example's `--adjoint` option and checkpoints that store the constructor arguments, makes the oscillator example report the loss of the recovered coupling, and widens the CI workflow's triggers; it changes no number reported here. Job Z4 also checked the blog post at `f743ee69a` against `bf0110fdf` ([`results/sherlock_Z4`](results/sherlock_Z4/README.md)). Job Z5 validated the final code `892293071` (r10) in the same way. It changes only two docstrings: the example's reload snippet loads the checkpoint with `map_location='cpu'` and calls `model.eval()`, and the `KuramotoConv` note on batching qualifies the agreement of batched and separately integrated graphs for adaptive solvers (with docstrings removed, the abstract syntax trees equal those of `bf0110fdf`); it changes no number reported here. Job Z5 also ran the Python blocks and the install command of the PR body ([`results/sherlock_Z5`](results/sherlock_Z5/README.md)). Job Z6 validated the final code `529962bbc` (r11) in the same way. It changes only documentation: the docstrings and comments of the two modules, the descriptions of the examples in `examples/contrib/README.md` and the examples' docstrings (with docstrings and comments removed, the abstract syntax trees equal those of `892293071`); it changes no number reported here. Job Z6 also ran the PR's CI workflow in the Python 3.10 and PyTorch 2.12.0 environment of PyG's setup action ([`results/sherlock_Z6`](results/sherlock_Z6/README.md)). The raw logs and results are in [`results/sherlock_A`](results/sherlock_A), [`results/sherlock_B`](results/sherlock_B), [`results/sherlock_C`](results/sherlock_C), [`results/sherlock_D`](results/sherlock_D), [`results/sherlock_E`](results/sherlock_E), [`results/sherlock_F`](results/sherlock_F), [`results/sherlock_G`](results/sherlock_G), [`results/sherlock_H`](results/sherlock_H), [`results/sherlock_I`](results/sherlock_I), [`results/sherlock_J`](results/sherlock_J), [`results/sherlock_K`](results/sherlock_K), [`results/sherlock_L`](results/sherlock_L), [`results/sherlock_M`](results/sherlock_M), [`results/sherlock_N`](results/sherlock_N), [`results/sherlock_O`](results/sherlock_O), [`results/sherlock_P`](results/sherlock_P), [`results/sherlock_Q`](results/sherlock_Q), [`results/sherlock_Q2`](results/sherlock_Q2), [`results/sherlock_R`](results/sherlock_R), [`results/sherlock_S`](results/sherlock_S), [`results/sherlock_T`](results/sherlock_T), [`results/sherlock_V`](results/sherlock_V), [`results/sherlock_W`](results/sherlock_W), [`results/sherlock_Z`](results/sherlock_Z), [`results/sherlock_Z2`](results/sherlock_Z2), [`results/sherlock_Z3`](results/sherlock_Z3), [`results/sherlock_Z3b`](results/sherlock_Z3b), [`results/sherlock_Z4`](results/sherlock_Z4), [`results/sherlock_Z5`](results/sherlock_Z5) and [`results/sherlock_Z6`](results/sherlock_Z6).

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
| I | Sherlock `sh04-18n32` | CPU, 4 threads | `8b3c02a33` (the PR tree of `kuramoto-gnn`) | validation of the head at the time: `mypy`, tests, example, documentation build, `torch_sparse` path, lint tools |
| J | Sherlock `sh03-17n14` | A30 MIG slice (1 thread) and CPU (3 threads), side by side | `3b84d330a` | `pre-commit`; the paper's Cora setting; over-smoothing on CiteSeer and PubMed with two deep baselines; WebKB; system identification |
| K | Sherlock `sh03-17n14` | A30 MIG slice (1 thread) and CPU (3 threads), side by side | `3b84d330a` | over-smoothing on PubMed (the runs job J did not finish); ogbn-arxiv baselines |
| L | Sherlock `sh03-15n01` | NVIDIA GeForce RTX 3090 (24 GB) | `3b84d330a` | ogbn-arxiv: baselines with 500 epochs, KuramotoGNN (paper equation, CSR input; out of memory) |
| M | Sherlock `gpu` partition, one batch job per step | RTX 2080 Ti (11 GB; PubMed T = 16 and 32), V100 (16 and 32 GB; PubMed T = 64, ogbn-arxiv with `edge_index`), V100 (32 GB) and RTX 3090 (ogbn-arxiv with CSR) | `3b84d330a` | over-smoothing on PubMed (seeds 1 and 2 at T = 16, T = 32 and 64); KuramotoGNN on ogbn-arxiv, seeds 0–2 |
| N | Sherlock `sh02-13n13` | Tesla V100-SXM2 (16 GB) | `3b84d330a` | memory of the `torch.sparse` backward pass ([`sparse_memory_check.py`](sparse_memory_check.py)) |
| O | Sherlock `sh02-01n28` | CPU, 4 threads | `24e49ee11`, which differs from `e0cd40a4e` only in the line wrapping of one help text of the example (see the last section) | validation of the head at the time, as in job I |
| P | Sherlock `normal` partition, one array task per run (two to ten runs for the stored settings); `gpu` partition, one batch job per one to five T values; smoke runs and diagnostics in `dev` sessions | CPU, 4 threads; GeForce RTX 2080 Ti (11 GB); A30 MIG 1g.6gb slice (smoke runs) | `e0cd40a4e` with the scripts at `8c2efe5ec` (10 reruns at `a14bb6855`; smoke runs also at `d53482eda`) | [remaining datasets of Table 1](#remaining-datasets-of-table-1-official-protocol) with the official protocol; [roman-empire and amazon-ratings](#heterophilous-graphs-of-table-7) |
| Q | Sherlock `normal` and `gpu` partitions, one batch job per step | CPU, 4 threads (held-out prediction, WebKB, validation); RTX 2080 Ti (11 GB; ogbn-arxiv, paper equation and baselines) V100-SXM2 (16 GB) and L40S (48 GB; ogbn-arxiv, official options) | `e0cd40a4e` (the PR code) with the scripts of `7f9016e56`, `d53482eda` and `8c2efe5ec` (see Code version); validation of `4fe7a74ed` | held-out trajectory prediction; WebKB at T = 0.1, 1 and 4; ogbn-arxiv with Euler steps of 0.1 and with 500 epochs, baselines with 100 epochs; validation of `4fe7a74ed` |
| Q2 | Sherlock `sh02-01n32` | CPU, 4 threads | `08ad2b28d` | validation of the head at the time, as in jobs I, O and Q |
| R | Sherlock `normal` (`sh02-01n32`) and `gpu` (`sh03-12n08`, `sh03-12n16`; for PubMed `sh02-13n13`, `sh02-15n09`, `sh02-16n05`, `sh02-16n06` and `sh03-13n01`) partitions, one batch job per task (on PubMed, per model) | CPU, 4 threads (code blocks of the blog, the blog's example, system identification); GeForce RTX 2080 Ti (11 GB; frequency controls on Cora and CiteSeer); V100 (16 and 32 GB) and V100S (32 GB) (frequency controls on PubMed) | `6745a51d6` (`a14bb6855` with the controls; the scripts committed here, with the `KuramotoGNN` code of `e0cd40a4e`) for the frequency controls, `a14bb6855` for system identification, `08ad2b28d` for the code blocks and the example | [frequency controls](#frequency-controls) on Cora, CiteSeer and PubMed, the coupling fit of system identification over 30 seeds, the code blocks of the blog post at `369786faa` |
| S | Sherlock `gpu` partition, one batch job or array per step (`sh03-12n*` and `sh03-13n06`); `normal` partition for the validation (`sh03-08n44`) and its `torch_sparse` rerun (`sh02-01n56`) | GeForce RTX 2080 Ti (11 GB; the study); CPU, 4 threads (validation) | `8145167d1`, with the harness of `551166abe` (the pilot at `55a592b13`) | the [controlled study](study/PROTOCOL.md) on Cora and Actor ([`results/sherlock_S`](results/sherlock_S)); validation of `8145167d1` |
| T | Sherlock `gpu` partition, one batch job per dataset (`sh03-12n03` and `sh03-12n09`) | GeForce RTX 2080 Ti (11 GB) | `8145167d1`, with the harness of `551166abe` | the K = 4 point of job S's coupling sweep at RK4 step sizes 1, 0.5, 0.25 and 0.125, and K = 2 at 0.25 (T = 8, validation only; [`results/sherlock_T`](results/sherlock_T)) |
| V | Sherlock `dev` partition (`sh04-18n31`), two interactive steps (jobs 55288535 and 55289040) | CPU, 4 threads | `8145167d1` (the PR tree, and the public `kuramoto-gnn` branch that the installation block clones), with the blog post at `6e394490c` | the code blocks, the example and the installation block of the final blog post; Figure 1 as a PNG for the Medium version |
| W | Sherlock `normal` partition, batch jobs 55311503 (`sh04-01n28`) and 55315204 (`sh04-01n22`); `dev` partition (`sh04-18n31`), interactive job 55312220 | CPU, 4 threads | `44530c8e7`, with the blog post at `987415195` | validation of `44530c8e7` and the code blocks and example of the blog post ([`results/sherlock_W`](results/sherlock_W)) |
| Z | Sherlock `normal` partition, batch jobs 55364086 (`sh02-01n17`; validation), 55364378 (`sh04-01n25`; blog post) and 55364376 (`sh02-10n60`; PyG's test suite); `dev` partition (`sh03-17n14`), interactive job 55364377 | CPU, 4 threads (the test suite: 8 CPUs, two runs of 4 threads side by side); NVIDIA A30 MIG 1g.6gb slice with 4 CPUs (interactive job) | `25e47d72c`, with the blog post at `d569a28fb` | validation of `25e47d72c` on CPU and GPU, PyG's test suite on it and its base `ea2c5f62d`, and the code blocks, tutorial notebook and example of the blog post ([`results/sherlock_Z`](results/sherlock_Z)) |
| Z2 | Sherlock `normal` partition, batch jobs 55393561 (`sh03-08n31`; validation), 55396047 (`sh02-10n50`; blog post) and 55394523 (`sh02-08n42`; the blog post's previous revision); `dev` partition (`sh03-17n14`), interactive job 55393562 | CPU, 4 threads; NVIDIA A30 MIG 1g.6gb slice with 4 CPUs (interactive job) | `cc5a7d466`, with the blog post at `a70c86b86` (and at `7a0a057ba`) | validation of `cc5a7d466` on CPU and GPU, and the code blocks, tutorial notebook, example and installed branch of the blog post ([`results/sherlock_Z2`](results/sherlock_Z2)) |
| Z3 | Sherlock `normal` partition, batch job 55398825 (`sh02-01n48`; validation); `dev` partition (`sh03-17n14`), interactive job 55398823 | CPU, 4 threads; NVIDIA A30 MIG 1g.6gb slice with 4 CPUs (interactive job) | `d6a2db7da` | validation of `d6a2db7da` on CPU and GPU ([`results/sherlock_Z3`](results/sherlock_Z3)) |
| Z3b | Sherlock `normal` partition, batch job 55422144 (`sh04-01n23`; validation); `dev` partition, interactive jobs 55422142 (`sh03-17n14`; GPU) and 55424341 (`sh04-18n31`; blog post) | CPU, 4 threads; NVIDIA A30 MIG 1g.6gb slice with 4 CPUs (job 55422142) | `328874e26`, with the blog post at `4f2d7b797` | validation of `328874e26` on CPU and GPU, and the code blocks, tutorial notebook, example and installed branch of the blog post ([`results/sherlock_Z3b`](results/sherlock_Z3b)) |
| Z4 | Sherlock `normal` partition, batch job 55433439 (`sh03-08n37`; validation); `dev` partition, interactive jobs 55433438 (`sh03-17n14`; GPU) and 55436304 (`sh04-18n32`; blog post) | CPU, 4 threads; NVIDIA A30 MIG 1g.6gb slice with 4 CPUs (job 55433438) | `bf0110fdf`, with the blog post at `f743ee69a` | validation of `bf0110fdf` on CPU and GPU, including the example's `--adjoint` and `--checkpoint` options, and the code blocks, tutorial notebook, example and installed branch of the blog post ([`results/sherlock_Z4`](results/sherlock_Z4)) |
| Z5 | Sherlock `normal` partition, batch job 55437582 (`sh04-01n29`; validation); `dev` partition, interactive jobs 55437581 (`sh03-17n14`; GPU) and 55447475 (`sh04-18n31`; blog check) | CPU, 4 threads; NVIDIA A30 MIG 1g.6gb slice with 4 CPUs (job 55437581) | `892293071` | validation of `892293071` on CPU and GPU, including the reload of CPU and GPU checkpoints as the example's docstring shows, and the Python blocks and install command of the PR body; blog check of the blog post at `59019f01e` ([`results/sherlock_Z5`](results/sherlock_Z5)) |
| Z6 | Sherlock `normal` partition, batch jobs 55447818 (`sh04-13n29`; validation) and 55451042 (`sh04-01n20`; CI workflow); `dev` partition, interactive jobs 55447808 (`sh03-17n14`; GPU) and 55451887 (`sh04-18n31`; blog check) | CPU, 4 threads; NVIDIA A30 MIG 1g.6gb slice with 4 CPUs (job 55447808); the CI workflow in a `python:3.10` container (Python 3.10.22, PyTorch 2.12.0+cpu) | `529962bbc` | validation of `529962bbc` as in job Z5, the PR's CI workflow in the environment of PyG's setup action, and the blog check of the blog post at `59019f01e` against `529962bbc` ([`results/sherlock_Z6`](results/sherlock_Z6)) |
| Z7 | Sherlock `dev` partition, interactive jobs 55455479 (`sh03-17n14`; benchmark and GPU seed sweep) and 55456633 (`sh03-17n14`; GPU); `normal` partition, batch jobs 55455480 (`sh03-08n34`; CPU seed sweep), 55456632 (`sh03-08n44`; validation), 55456635 (`sh03-01n31`; CI environments), 55456634 and 55458020 (clean installs) and 55458019 (`sh04-01n22`; blog check) | CPU, 4 threads; NVIDIA A30 MIG 1g.6gb slice with 4 CPUs (jobs 55455479, 55456633); the CI environments in a `python:3.10` container (PyTorch 2.12.0+cpu) and the clean installs in a `python:3.12` container (PyTorch 2.15.0+cpu) | `529962bbc` (benchmark, seed sweeps), `d45b4dde6` (the rest) | a benchmark of the final layer and model code against an MLP, GCN and GAT on Cora and PubMed ([`final_benchmark.py`](final_benchmark.py)), the tests with 20 random seeds on CPU and GPU ([`seed_plugin.py`](seed_plugin.py)), validation of `d45b4dde6` as in job Z6 with the docstring examples ([`docstring_snippets.py`](docstring_snippets.py)), the tests in three environments of PyG's setup action, the PR body's install commands in bare containers, and the blog check of the blog post at `d294c4298` against `d45b4dde6` ([`results/sherlock_Z7`](results/sherlock_Z7)) |

Jobs A–E and H use the Sherlock modules `py-pytorch/2.10.0_py314` (Python 3.14.2, PyTorch 2.10.0, CUDA 12.8, built with GCC 12.4.0), `py-scipy/1.16.3_py314` and `py-scikit-learn/1.8.0_py314`, with `numpy==2.3.5` and `torchdiffeq==0.2.5`; jobs D, E and H add `py-matplotlib/3.10.8_py314`, jobs F, G, I, O and Q2 and the validation step of job Q use the first two modules only, jobs J–M and P and the other steps of job Q add `py-matplotlib/3.10.8_py314` and `py-pandas/2.3.3_py314` (for `ogb==1.3.6`, installed into job-local storage), job N adds `py-pandas/2.3.3_py314` only, and job R adds `py-matplotlib/3.10.8_py314` only. Full package lists are in `versions.log` for jobs A and B and in `pip_freeze.log` for jobs D and E; the `versions.log` of the other jobs records the loaded modules and the versions of the main packages (for job C only the GPU and the PyTorch version, and for job N only the GPU, with the PyTorch version in `diag.log`).
The commits differ only in the experiment scripts:
* `4b2f52bf4` changes plotting only;
* `afb390806` adds the diffusion control and runs the step-size study for each seed;
* `6098629ba` makes the synchronization study use the weights of the epoch selected by validation accuracy;
* `c8ac8f0cf` draws the bands of the over-smoothing figure over the range of seeds.

Job H ran [`embedding.py`](embedding.py) and [`plot_blog_figures.py`](plot_blog_figures.py) on top of `c8ac8f0cf`. Of the other scripts that jobs A–H ran, `public_split.py`, `solvers.py`, `synchronization.py` and `ablation.py` have changed at most in their docstrings since, while `common.py`, `oversmoothing.py`, `compare_official.py` and `plot_results.py` have been extended for the later jobs. After job H, blog Figures 4 and 8 were redrawn from its results with the final layout of the two scripts (`embedding.py --replot` and `plot_blog_figures.py`, in a one-minute step of a dev allocation); `results/sherlock_H` holds the redrawn figures.
The check scripts [`snippet_test.py`](snippet_test.py), [`sparse_tensor_check.py`](sparse_tensor_check.py) and [`sparse_conditioning_check.py`](sparse_conditioning_check.py) were added to this directory after the jobs that ran them, unchanged except for their usage lines. Job R replaced `snippet_test.py` by a stricter version (see the last section); the history of this file holds the version that jobs A and H ran.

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
`kuramoto_omega0` sets all natural frequencies to zero instead of Ω = X(0). This removes both the differences between the nodes' frequencies and the input-dependent driving term: without coupling, the layer returns X(T) = (1 + T) X(0) with Ω = X(0), but X(0) with Ω = 0. The control therefore tests the contribution of the frequency term Ω = X(0) as a whole, not of distinct frequencies alone; the [frequency controls](#frequency-controls) below separate the two.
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
* For both equal-frequency models, the loss of accuracy at long T comes with a worse fit of the training nodes (last-epoch training loss 0.23–0.25 at T ≤ 4 vs. 0.40–0.43 at T = 64; training accuracy at the selected epoch 98–100% vs. 90–91%). Their Dirichlet energy falls from T = 4 to T = 8 (from 0.119 to 0.094 with zero frequencies and from 0.112 to 0.094 for diffusion), where their accuracy drops by about 2 points, but then stays at 0.094–0.099 up to T = 64 while their accuracy drops by another 4–5 points; their MAD dips at T = 8 (0.26) and is highest at T = 64 (0.40–0.41). KuramotoGNN's energy falls as well (from 0.101 at T = 4 to 0.071 at T = 64) without a loss of accuracy, so the energy does not separate the models. On Cora, the further accuracy loss of the zero-frequency models beyond T = 8 thus shows up as a harder optimization problem rather than as measurably smoother representations at the selected epoch. In the rerun of job R, their worse fit also holds in eval mode at the selected epoch, but it already sets in at T = 4, before their test accuracy drops (see [frequency controls](#frequency-controls)).
* GCN accuracy collapses beyond 4 layers, and at 16 or more layers its representations are almost parallel (mean MAD 0.007–0.044, single runs up to 0.11). Their last-epoch training loss also stays at about 1.8, close to that of uniform predictions (ln 7 ≈ 1.95), so deep GCNs fail to train here as well, which these results do not separate from over-smoothing.
* The Dirichlet energy does not order the models by accuracy: deep GCNs add the same bias to all nodes in every layer, which keeps the energy of their nearly parallel representations away from zero. MAD is the more telling measure here.

## Frequency controls

```bash
for m in diffusion_source kuramoto_permuted kuramoto_shared kuramoto kuramoto_omega0 diffusion; do
  python oversmoothing.py --dataset Cora --models $m --out results/controls/cora_$m.json
done
for m in kuramoto diffusion_source kuramoto_permuted kuramoto_omega0 diffusion; do
  python oversmoothing.py --dataset CiteSeer --models $m --out results/controls/citeseer_$m.json
  python oversmoothing.py --dataset PubMed --models $m --out results/controls/pubmed_$m.json
done
```

The zero-frequency control of the previous section removes two things at once: the differences between the nodes' frequencies, and the driving term X(0), the encoder's output, which is also the initial state of the layer. Three further models of [`oversmoothing.py`](oversmoothing.py) take the two apart, with all other settings as in `kuramoto`:
* `diffusion_source`: the diffusion control with Ω = X(0), *i.e.*, dx_i/dt = x_i(0) + Σ_j a_ij (x_j − x_i). It keeps the driving term and replaces the sine coupling by its linearization.
* `kuramoto_permuted`: Ω = X(0) with its rows permuted over the nodes, by one random permutation that is the same for every seed and T. The frequencies stay distinct and keep their distribution, but each node is driven by the features of another node.
* `kuramoto_shared`: the same frequency for every node, the mean of X(0) over the nodes.

Job R ran them on Cora, with reruns of `kuramoto`, `kuramoto_omega0` and `diffusion`, on an RTX 2080 Ti with the seeds of job A. It also recorded `train_loss_eval`, the cross-entropy of the training nodes in eval mode with the weights of the selected epoch; the last-epoch training loss of the previous section is the train-mode loss, with dropout, of the last epoch. Test accuracy (%), mean ± sample std over 3 seeds:

| Model | T = 1 | T = 2 | T = 4 | T = 8 | T = 16 | T = 32 | T = 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KuramotoGNN, Ω = X(0) | 76.7 ± 0.3 | 80.5 ± 0.2 | 81.9 ± 0.2 | 82.1 ± 0.4 | 81.4 ± 0.8 | 81.6 ± 0.4 | 80.5 ± 0.5 |
| Diffusion, Ω = X(0) | 76.5 ± 0.2 | 80.5 ± 0.1 | 81.9 ± 0.4 | 82.2 ± 0.6 | 81.4 ± 0.8 | 81.2 ± 0.2 | 80.6 ± 0.8 |
| KuramotoGNN, Ω = X(0) permuted | 54.4 ± 0.8 | 48.7 ± 1.7 | 53.3 ± 1.8 | 64.1 ± 0.7 | 72.8 ± 0.8 | 75.3 ± 1.0 | 76.8 ± 1.3 |
| KuramotoGNN, Ω = mean of X(0) | 79.9 ± 0.5 | 81.0 ± 0.7 | 78.9 ± 1.9 | 76.1 ± 0.8 | 41.3 ± 5.3 | 32.1 ± 0.2 | 31.9 ± 0.0 |
| KuramotoGNN, Ω = 0 | 79.8 ± 0.4 | 80.8 ± 0.7 | 80.7 ± 1.3 | 79.0 ± 0.6 | 79.0 ± 1.0 | 76.7 ± 1.2 | 75.9 ± 0.6 |
| Diffusion, Ω = 0 | 79.8 ± 0.7 | 81.3 ± 0.3 | 80.9 ± 0.1 | 78.9 ± 0.4 | 79.6 ± 0.9 | 78.7 ± 1.0 | 74.6 ± 0.7 |

The fit of the training nodes at the selected epoch (accuracy, and `train_loss_eval`), mean ± sample std over the same runs:

| Model | Training acc. (%), T = 4 | T = 64 | Training loss, T = 4 | T = 64 |
| --- | --- | --- | --- | --- |
| KuramotoGNN, Ω = X(0) | 99.8 ± 0.4 | 98.8 ± 0.4 | 0.06 ± 0.07 | 0.05 ± 0.02 |
| Diffusion, Ω = X(0) | 99.8 ± 0.4 | 98.6 ± 1.4 | 0.07 ± 0.08 | 0.09 ± 0.07 |
| KuramotoGNN, Ω = X(0) permuted | 100.0 ± 0.0 | 95.5 ± 3.7 | 1.03 ± 0.63 | 0.29 ± 0.24 |
| KuramotoGNN, Ω = mean of X(0) | 92.4 ± 1.5 | 14.3 ± 0.0 | 1.25 ± 0.36 | 1.95 ± 0.00 |
| KuramotoGNN, Ω = 0 | 95.0 ± 3.8 | 91.9 ± 5.5 | 0.60 ± 0.38 | 0.35 ± 0.17 |
| Diffusion, Ω = 0 | 94.8 ± 3.9 | 94.3 ± 1.2 | 0.68 ± 0.42 | 0.31 ± 0.04 |

* **The driving term, with a linear coupling.** `diffusion_source` matches KuramotoGNN at every T. The means differ by at most 0.4 points (T = 32), single seeds by at most 0.9 points, and the Dirichlet energy and MAD at the selected epoch by less than 0.005 and 0.02. On Cora, the linear coupling with Ω = X(0) therefore keeps the accuracy at long T as well as the sine coupling does, while both couplings lose it with Ω = 0. This agrees with the paper's argument that diffusion is the linearization of the Kuramoto model, although we did not measure the phase differences along the edges. The comparison is paired, which makes the agreement tighter than independent runs would give. Both models are built from the same seed, so they start from the same encoder and decoder weights (`DiffusionConv` draws its attention weights anew), and on the GPU they draw the same dropout masks. In 12 of the 21 pairs, the two runs select epochs at most one apart, and in 8 they reach the same test accuracy. With 3 seeds, the comparison cannot exclude differences of the size of the variation between seeds.
* **Distinct frequencies alone.** `kuramoto_permuted` fits the training nodes (99.3–100% training accuracy at the selected epoch for T ≤ 16) but generalizes poorly: it reaches 49–54% test accuracy at T ≤ 4, and its accuracy rises with T, which we did not investigate. Up to T = 32 it stays below the zero-frequency control, at T = 64 it is 0.8 points above it, and at every T it stays 3.7 points or more below KuramotoGNN. Distinct frequencies thus do not help by themselves; of the variants tested, only those that drive each node with its own features keep the accuracy at long T.
* **A shared frequency.** With the sine coupling, a frequency shared by all nodes only rotates all phases together. The coupling depends on phase differences and the attention on X(0), so the layer returns the output of the zero-frequency model plus Ω̄T, where Ω̄ is the shared frequency. This drift grows with T and passes through the ReLU to the decoder. `kuramoto_shared` matches the zero-frequency control up to T = 2, falls behind it from T = 4, and from T = 16 on, its training loss stays close to that of uniform predictions (1.91–1.96 at the selected and at the last epoch; ln 7 ≈ 1.95). At T = 64, every run reaches exactly 1/7 training accuracy and 31.9% test accuracy, as a constant prediction of the largest class would. In one run at T = 64, all representations after the ReLU are zero. The control thus measures how the model copes with a large common offset, not what equal nonzero frequencies do, and it does not separate the two parts of Ω = X(0).
* **The fit of the training nodes.** From T = 4 on, both couplings fit the training nodes worse with Ω = 0 than with Ω = X(0), also in eval mode at the selected epoch: `train_loss_eval` is 0.60 and 0.68 for the two zero-frequency models at T = 4, against 0.06 and 0.07, and 0.35 ± 0.17 and 0.31 ± 0.04 at T = 64, against 0.05 ± 0.02 for KuramotoGNN and 0.09 ± 0.07 for `diffusion_source`. Unlike the last-epoch loss, which rises with T for the zero-frequency models (here from 0.25 and 0.26 at T = 4 to 0.45 and 0.39 at T = 64), the selected-epoch loss does not grow with T. It depends on the epoch at which the validation accuracy peaks, which for these models comes later at long T (epochs 146–196 at T = 64, 43–125 at T = 4) and for some other runs as early as epoch 7, so it also varies more between seeds (KuramotoGNN at T = 16: 0.47 ± 0.71).
* **Reruns.** The reruns of `kuramoto`, `kuramoto_omega0` and `diffusion` ran on a different GPU and on the `KuramotoGNN` code of `e0cd40a4e` instead of `ab160ff54`. Their means differ from those of jobs A and C by at most 1.9 points (the zero-frequency control at T = 64: 75.9% vs. 74.1%), within the variation between seeds. In the rerun, KuramotoGNN is 1.6 points below its best (T = 8) at T = 64, against at most one point in job A, and the zero-frequency controls lose 4.9 and 6.7 points from their best (jobs A and C: 7.3 and 6.3). Their fit of the training nodes also worsens earlier in the rerun: at T = 4, where their test accuracy is still within 0.4 points of its best, they reach 95.0% and 94.8% training accuracy at the selected epoch (99.3–100% at T ≤ 2, and 91.9% and 94.3% at T = 64), so the worse fit does not follow the loss of test accuracy closely.

### CiteSeer and PubMed

Job R then ran the same controls except `kuramoto_shared` on CiteSeer and PubMed, with the settings and seeds of [Over-smoothing on CiteSeer and PubMed](#over-smoothing-on-citeseer-and-pubmed-and-two-deep-baselines) and with reruns of `kuramoto`, `kuramoto_omega0` and `diffusion`: CiteSeer in one job on an RTX 2080 Ti, PubMed in one job per model on V100 GPUs. Test accuracy (%), mean ± sample std over 3 seeds:

CiteSeer:

| Model | T = 1 | T = 2 | T = 4 | T = 8 | T = 16 | T = 32 | T = 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KuramotoGNN, Ω = X(0) | 67.4 ± 0.9 | 69.9 ± 0.8 | 70.1 ± 0.5 | 69.8 ± 0.5 | 70.0 ± 0.6 | 70.4 ± 0.5 | 68.4 ± 1.2 |
| Diffusion, Ω = X(0) | 67.5 ± 0.7 | 69.7 ± 0.6 | 70.5 ± 1.2 | 70.1 ± 0.7 | 70.1 ± 0.6 | 70.3 ± 0.5 | 69.1 ± 1.2 |
| KuramotoGNN, Ω = X(0) permuted | 49.9 ± 1.6 | 40.1 ± 0.9 | 37.3 ± 1.3 | 41.1 ± 1.2 | 46.2 ± 0.9 | 51.4 ± 1.1 | 53.6 ± 0.7 |
| KuramotoGNN, Ω = 0 | 70.1 ± 0.4 | 71.1 ± 0.6 | 70.7 ± 0.6 | 70.6 ± 1.2 | 70.8 ± 0.8 | 70.7 ± 0.4 | 69.8 ± 0.3 |
| Diffusion, Ω = 0 | 70.1 ± 0.5 | 71.0 ± 0.7 | 70.8 ± 0.6 | 70.5 ± 1.2 | 70.5 ± 1.0 | 70.5 ± 0.2 | 69.8 ± 0.4 |

PubMed:

| Model | T = 1 | T = 2 | T = 4 | T = 8 | T = 16 | T = 32 | T = 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KuramotoGNN, Ω = X(0) | 77.9 ± 1.1 | 78.7 ± 0.3 | 78.8 ± 0.1 | 78.6 ± 0.5 | 78.8 ± 0.4 | 79.3 ± 0.2 | 78.9 ± 0.6 |
| Diffusion, Ω = X(0) | 77.9 ± 1.0 | 78.7 ± 0.4 | 78.5 ± 0.2 | 78.6 ± 0.5 | 78.8 ± 0.4 | 79.0 ± 0.6 | 79.0 ± 0.4 |
| KuramotoGNN, Ω = X(0) permuted | 59.5 ± 0.2 | 49.7 ± 1.6 | 45.1 ± 0.8 | 45.8 ± 1.8 | 51.5 ± 1.3 | 61.1 ± 0.4 | 66.7 ± 1.0 |
| KuramotoGNN, Ω = 0 | 79.0 ± 0.2 | 78.6 ± 0.3 | 79.6 ± 0.7 | 78.7 ± 0.6 | 78.6 ± 0.6 | 78.4 ± 1.3 | 71.9 ± 1.3 |
| Diffusion, Ω = 0 | 79.0 ± 0.2 | 78.6 ± 0.2 | 78.9 ± 0.7 | 79.0 ± 0.7 | 78.6 ± 0.1 | 78.1 ± 1.0 | 71.7 ± 1.5 |

* **The driving term, with a linear coupling.** As on Cora, `diffusion_source` matches KuramotoGNN at every T. The means differ by at most 0.7 points on CiteSeer (T = 64) and 0.3 points on PubMed (T = 4), single seeds by at most 1.5 and 0.7 points, and the mean Dirichlet energy and MAD at the selected epoch by less than 0.002 and 0.06 on CiteSeer and 0.002 and 0.05 on PubMed. The runs are paired by seed as on Cora, although on PubMed the two models ran in separate jobs on different V100 GPUs. The two runs select epochs at most one apart in 14 (CiteSeer) and 8 (PubMed) of the 21 pairs, and reach the same test accuracy in 5 and 6.
* **Distinct frequencies alone.** `kuramoto_permuted` again fits the training nodes at short T (99.2–100% training accuracy at T ≤ 4 on CiteSeer, 95.0–100% on PubMed) but generalizes poorly. Its test accuracy is lowest at T = 4 (37.3% and 45.1%) and rises up to T = 64 (53.6% and 66.7%). It stays 15–33 points below KuramotoGNN on CiteSeer and 12–34 points on PubMed, and below the zero-frequency control at every T on both.
* **Where the zero-frequency controls lose accuracy.** On CiteSeer, they do not: both stay within 1.3 points of their best at every T, and KuramotoGNN is not ahead of them at any T, as in job J. CiteSeer therefore does not separate the two parts of Ω = X(0); it only shows that the linear coupling does as well as the sine coupling with Ω = X(0), and that permuted frequencies cost accuracy. On PubMed, the zero-frequency controls stay within 1.2 points of KuramotoGNN up to T = 32 and fall behind it by 7.0 and 7.2 points at T = 64 (71.9% and 71.7%), while `diffusion_source` stays at 79.0%. On PubMed, the separation thus rests on T = 64 alone.
* **The fit of the training nodes.** On PubMed, the zero-frequency controls fit the training nodes worse in eval mode at the selected epoch than KuramotoGNN also where their test accuracy is the same (`train_loss_eval` 0.05–0.10 vs. 0.01–0.03 at T ≤ 16), as on Cora at T = 4.
* **Reruns.** On CiteSeer, the reruns of `kuramoto`, `kuramoto_omega0` and `diffusion` differ from the means of job J by at most 1.8 points (diffusion at T = 1: 70.1% vs. 68.3%) and do not change its conclusion. On PubMed at T = 64, which job M also ran on V100 GPUs, the reruns repeat its runs: the same selected epoch in all 9 runs, and the same test accuracy in 8 (the ninth differs by 0.1 points). They confirm those runs but are not independent of them. At T = 8–32, which jobs J, K and M ran on the A30 MIG slice and an RTX 2080 Ti, the reruns of the zero-frequency controls lie 0.8–4.4 points above the earlier means (at T = 32, 78.4% vs. 74.0% and 78.1% vs. 75.1%, more than the variation between seeds), while those of KuramotoGNN differ by at most 0.7 points. So the decline of the zero-frequency controls on PubMed from T = 8 on, reported in [Over-smoothing on CiteSeer and PubMed](#over-smoothing-on-citeseer-and-pubmed-and-two-deep-baselines), did not recur before T = 64 in the rerun. We did not test whether the GPU causes this difference.

These controls cover Cora, CiteSeer and PubMed, with 3 seeds each (on CiteSeer and PubMed without `kuramoto_shared`).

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
* The other four settings change accuracy by less than 0.4 points on average when changed alone, which is within the variation between splits. Paired over the 10 splits ([`paired_stats.py`](paired_stats.py) `--preset ablation`, see [Paired statistics](#paired-statistics)), the 95% confidence intervals of their mean differences lie between −0.45 and +1.00 points (the widest, −0.25 to +1.00, for detached Ω), and a TOST equivalence test with a margin of ±1 point accepts equivalence for all four (p ≤ 0.026). Normalization over sources (−4.54, 95% CI −5.64 to −3.44) and the official options (−1.08, −1.75 to −0.41) lower accuracy significantly (paired t p ≤ 0.006, Wilcoxon p = 0.002).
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
* Paired over the 10 splits ([`paired_stats.py`](paired_stats.py) `--preset cora_official`), the official code minus our paper equation is −0.13 points at T = 12 and K = 1 (95% CI −0.70 to +0.44), and the official code minus our model with the official options is +0.02 points at T = 8 and K = 0.9 (−0.09 to +0.13). A TOST equivalence test with a margin of ±1 point accepts equivalence in both cases (p = 0.004 and p = 4 × 10⁻⁹). Only the second compares the same equation, so only it is evidence that the two implementations agree; the first shows that at T = 12 and K = 1 the official variant and the paper equation reach the same accuracy within ±1 point. Neither reproduces the paper: with the sample standard deviation, the official code's 81.26% is 3.92 points, or 8.6 standard errors of our mean, below the reported 85.18%. Our splits differ from the paper's 100, though, and the paper's run-to-run spread does not enter this comparison.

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

* On PubMed, the Cora result returns. Up to T = 4, the three ODE models are within one point of each other. From T = 8 on, KuramotoGNN stays between 78.9% and 79.3%, while zero frequencies and diffusion fall behind it, by 1.2–1.8 points at T = 16, 3.9–5.0 points at T = 32 (74.0% and 75.1%) and 7.1–7.2 points at T = 64 (71.8% and 71.7%), about as much as on Cora. In a rerun on V100 GPUs (job R, see [frequency controls](#citeseer-and-pubmed)), the two controls stay within 1.2 points of KuramotoGNN up to T = 32 and fall behind it only at T = 64, by 7.0 and 7.2 points; the runs at T = 8–32 in this table ran on other GPUs.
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

* With the official options, KuramotoGNN lands 2.3–4.3 points below Table 8 of the paper. These gaps are 1.6–2.6 standard errors of our 10-split means (sample std), so our runs neither establish nor rule out a difference from the paper's numbers, and the settings differ (T and K are our choice, one run per split). That the gaps are smaller than the standard deviation of our 10 splits is no evidence of agreement: the split-to-split spread on WebKB is 3–6 points, much larger than the gaps we want to resolve.
* At T = 0.01, the phases barely move during the integration, so we expect the KuramotoGNN variants to behave like the MLP, which ignores the graph. The 10 splits cannot tell them apart (table below). The paired differences between KuramotoGNN and the MLP are +0.3, −1.6 and +1.9 points, with 95% confidence intervals 4.5–10.4 points wide. A TOST test with a margin of ±2 points does not accept equivalence either, so "MLP-like" is our reading of the dynamics at T = 0.01, not a measured equivalence. Learned and zero natural frequencies are equivalent within ±2 points only on Wisconsin.
* GCN, which averages over neighbors, is 23–36 points worse than the other models on these heterophilic graphs, on every split (paired t p < 10⁻⁵). It also lacks their input dropout and uses optimizer settings tuned for KuramotoGNN.

Paired comparisons over the 10 splits ([`paired_stats.py`](paired_stats.py) `--preset webkb`; differences A − B in points, TOST margin ±2 points):

| Dataset | A vs. B | Mean diff. [95% CI] | Paired t p | Wilcoxon p | A better / worse / equal | Equivalent (TOST p) |
| --- | --- | --- | --- | --- | --- | --- |
| Texas | `kuramoto` vs. `mlp` | +0.27 [−4.92, +5.46] | 0.91 | 0.91 | 4 / 5 / 1 | no (0.24) |
| | `kuramoto_official` vs. `mlp` | −1.35 [−6.91, +4.21] | 0.60 | 0.65 | 4 / 5 / 1 | no (0.40) |
| | `kuramoto` vs. `kuramoto_omega0` | −0.81 [−3.05, +1.43] | 0.43 | 0.81 | 2 / 3 / 5 | no (0.13) |
| Wisconsin | `kuramoto` vs. `mlp` | −1.57 [−3.84, +0.70] | 0.15 | 0.25 | 0 / 3 / 7 | no (0.34) |
| | `kuramoto_official` vs. `mlp` | +0.20 [−2.14, +2.53] | 0.85 | 1.00 | 2 / 4 / 4 | no (0.057) |
| | `kuramoto` vs. `kuramoto_omega0` | −0.59 [−1.53, +0.36] | 0.19 | 0.50 | 0 / 2 / 8 | yes (0.004) |
| Cornell | `kuramoto` vs. `mlp` | +1.89 [−1.00, +4.78] | 0.17 | 0.28 | 8 / 2 / 0 | no (0.47) |
| | `kuramoto_official` vs. `mlp` | −0.27 [−3.49, +2.95] | 0.85 | 1.00 | 4 / 4 / 2 | no (0.13) |
| | `kuramoto` vs. `kuramoto_omega0` | −0.54 [−3.54, +2.45] | 0.69 | 0.81 | 4 / 3 / 3 | no (0.15) |

Against Table 8 of the paper (our mean ± standard error; the paper's mean is treated as a fixed number):

| Dataset | Paper | `kuramoto_official` | Gap (SE) | `kuramoto` | Gap (SE) |
| --- | --- | --- | --- | --- | --- |
| Texas | 85.4 | 81.08 ± 1.76 | −2.5 | 82.70 ± 1.98 | −1.4 |
| Wisconsin | 87.6 | 85.29 ± 1.47 | −1.6 | 83.53 ± 1.44 | −2.8 |
| Cornell | 77.49 | 73.24 ± 1.63 | −2.6 | 75.41 ± 1.30 | −1.6 |

### Longer integration times

```bash
python other_datasets.py --dataset $dataset --models kuramoto kuramoto_omega0 --time $T --out results/other_datasets/webkb_T/${dataset}_T$T.json  # T = 0.1, 1, 4
```

At T = 0.01, the graph hardly enters the model, so we repeated the paper-equation models at T = 0.1, 1 and 4, with the other settings unchanged (`dopri5`, K = 0.5). Test accuracy in %, mean ± population std over the 10 splits (CPU, 4 threads, job Q; T = 0.01 and the MLP from job J):

| Model | T | Texas | Wisconsin | Cornell |
| --- | --- | --- | --- | --- |
| `mlp` | – | 82.43 ± 4.72 | 85.10 ± 3.30 | 73.51 ± 4.65 |
| `kuramoto` | 0.01 | 82.70 ± 5.95 | 83.53 ± 4.31 | 75.41 ± 3.91 |
| | 0.1 | 81.62 ± 3.97 | 84.12 ± 5.07 | 75.41 ± 3.91 |
| | 1 | 78.38 ± 4.36 | 82.35 ± 4.80 | 72.43 ± 4.15 |
| | 4 | 79.73 ± 4.72 | 83.92 ± 4.71 | 71.62 ± 3.47 |
| `kuramoto_omega0` | 0.01 | 83.51 ± 5.05 | 84.12 ± 4.51 | 75.95 ± 2.55 |
| | 0.1 | 82.43 ± 3.68 | 83.14 ± 4.74 | 76.76 ± 2.76 |
| | 1 | 77.84 ± 4.65 | 84.71 ± 3.70 | 72.70 ± 3.07 |
| | 4 | 71.89 ± 4.39 | 80.98 ± 5.34 | 69.73 ± 7.13 |

* At no integration time is KuramotoGNN significantly better than the MLP, which ignores the graph. At T = 1 on Texas, KuramotoGNN is significantly worse than the MLP (−4.05 points, 95% CI −7.37 to −0.74, paired t p = 0.02, 8 of 10 splits worse). The other differences from the MLP are not significant (`paired_stats.py --preset files`).
* At T = 4, learned natural frequencies keep more accuracy than zero frequencies on all three graphs. Only on Texas is the difference significant: +7.84 points (95% CI +3.06 to +12.61, paired t p = 0.005, 9 of 10 splits better). On Wisconsin, it is +2.94 (−0.03 to +5.92, p = 0.052), and on Cornell +1.89 (−4.02 to +7.80, p = 0.49). Up to T = 1, the two do not differ significantly on any graph.
* So on these heterophilic graphs, longer integration does not help. What it shows, mainly on Texas, is that heterogeneous frequencies limit the loss of accuracy at long integration times, as on Cora and PubMed.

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

* On roman-empire, KuramotoGNN loses 3.7 points from T = 1 to T = 16 and stays above the MLP throughout, while with zero natural frequencies it loses 13.9 points and falls below the MLP from T = 4 on: as on Cora and PubMed, the frequency term Ω = X(0) matters at long integration times (see [Over-smoothing vs. integration time](#over-smoothing-vs-integration-time) for what this control removes). Both stay far below the 83.0% of the paper, whose settings we do not know; at T = 16, every run trains for all 500 epochs without stopping early.
* On amazon-ratings, KuramotoGNN gains accuracy with T up to T = 8 (44.75%, 2.9 points above the paper and 1.3 above GCN), and zero natural frequencies cost 2.0 points at T = 8. At T = 16, it stays at 44.12%, 1.3 points above zero natural frequencies.
* The 2-layer GCN, which averages over neighbors, is 14.5 points below the MLP on roman-empire and 4.6 points above it on amazon-ratings.
* Peak GPU memory of KuramotoGNN grows roughly linearly with T, since the RK4 steps are backpropagated directly: 0.4, 0.9, 1.6 and 2.9 GiB on roman-empire at T = 1, 4, 8 and 16 (0.8, 2.0, 3.6 and 6.8 GiB on amazon-ratings), at 0.017–0.36 s per epoch.

## ogbn-arxiv

```bash
python other_datasets.py --dataset ogbn-arxiv --models $model --seeds 0 1 2 --epochs 500 --out results/other_datasets/ogbn_arxiv_${model}_e500.json  # mlp, gcn
python other_datasets.py --dataset ogbn-arxiv --models $model --seeds 0 1 2 --epochs 100 --out results/other_datasets/ogbn_arxiv_${model}_e100.json  # mlp, gcn
python other_datasets.py --dataset ogbn-arxiv --models $model --seeds $seed --time 8 --out results/other_datasets/ogbn_arxiv_${model}_T8_edge_seed$seed.json  # kuramoto_official, kuramoto
python other_datasets.py --dataset ogbn-arxiv --models $model --seeds $seed --time 8 --method euler --step_size 0.1 --adjoint_method euler --adjoint_step_size 0.1 --out results/other_datasets/ogbn_arxiv_${model}_T8_euler01_seed$seed.json  # kuramoto_official, kuramoto
python other_datasets.py --dataset ogbn-arxiv --models kuramoto --seeds $seed --time 8 --epochs 500 --out results/other_datasets/ogbn_arxiv_kuramoto_T8_e500_seed$seed.json
python sparse_memory_check.py data
```

On ogbn-arxiv, [`other_datasets.py`](other_datasets.py) uses the official split and the hyperparameters of `best_params.py` (64 hidden channels, Adam, 100 epochs), with `dopri5` and the adjoint method (RK4 backward), as stored there, and K = 0.9, the largest coupling that `run_ogb.sh` sweeps. Table 9 of the paper reports 69.87 ± 0.2% for KuramotoGNN at T = 8, with "the Euler fixed step solver with step size 0.1". The released scripts would run differently again: for KuramotoGNN, `run_GNN.py` replaces the stored hidden size with its command-line default (16), `run_ogb.sh` sweeps T ∈ {3.5, 3.68, 3.7, 4, 4.6}, and the official loop runs 99 epochs (`range(1, epochs)`).

The runs in this section therefore follow the released code's settings, which differ from the paper's protocol in two ways; job Q tests both:
* **Solver.** Section 5.3 of the paper's supplement says that its ogbn-arxiv runs "used the Euler fixed step solver with step size 0.1". The released code uses `dopri5`: `run_ogb.sh` passes `--method dopri5`, and `best_params.py` stores `adjoint=True` with `adjoint_method='rk4'`. Job Q repeats both KuramotoGNN variants with the explicit Euler method at step size 0.1, forward and in the adjoint pass.
* **Training budget.** KuramotoGNN trains for the stored 100 epochs, and the MLP and GCN baselines of job L for 500. With different budgets, these runs do not establish which architecture is better, so job Q trains KuramotoGNN for 500 epochs and the baselines for 100.

* The 2-layer MLP and GCN baselines with the same hidden width and dropout reach 52.87 ± 0.05% and 68.59 ± 0.07% test accuracy (mean ± sample std) with 500 epochs (seeds 0–2, RTX 3090, job L). With 100 epochs, they reach 47.92 ± 0.32% and 60.29 ± 0.72% (seeds 0–2, RTX 2080 Ti, job Q; job K's CPU run of seed 0 gave 48.19% and 60.60%). The OGB paper (Hu et al., NeurIPS 2020) reports 55.50% and 71.74% for its larger 3-layer MLP and GCN (256 channels, 500 epochs).
* With CSR input, KuramotoGNN ran out of memory on every GPU we tried: with the official options on the 6 GB MIG slice (job K), a 24 GB RTX 3090 and 32 GB V100 GPUs (job M), and with the paper equation on the RTX 3090 (job L). Job N ([`sparse_memory_check.py`](sparse_memory_check.py), `results/sherlock_N/diag.log`) found the cause. When the values of a `torch.sparse` matrix require gradients, as the attention coefficients do, the backward pass of `torch.sparse.mm` in PyTorch 2.10 forms their gradient as a dense N × N matrix, for CSR and COO matrices alike; on ogbn-arxiv (N = 169,343), it asks for 106.8 GiB. On random graphs with ogbn-arxiv's mean degree, the peak memory of one product and its backward pass grows from 1.9 GiB at N = 19,717 (the size of PubMed) to 11.8 GiB at N = 50,000. At N = 169,343, the gradient w.r.t. the dense input alone needs 0.7 GiB, and a value gradient computed as a sampled dense-dense product (`torch.sparse.sampled_addmm`) 0.9 GiB, matching the edge-wise gradient to 8 × 10⁻⁶ (checked on the first 1,000 edges). The `edge_index` input avoids the dense gradient (7.4 GiB for the edge-wise product at the same size), so `other_datasets.py` now passes `edge_index` to KuramotoGNN on ogbn-arxiv as well. The CSR results on Cora, CiteSeer and PubMed are unaffected apart from their time and memory: the dense gradient is masked to the edges of the graph, and the gradients of CSR and `edge_index` inputs agree in float64 (`sparse_tensor_check.py`, see the last section).
* With `edge_index` input, KuramotoGNN with the official options reaches 65.93 ± 0.97% test accuracy (mean ± sample std) at T = 8 (seeds 0–2, V100 GPUs, job M; 9.5 GiB peak GPU memory and 3.0 s per epoch), 3.9 points below the 69.87% of Table 9 and below our 2-layer GCN with 500 epochs. Its training, validation and test accuracies lie within about one point of each other, and its best validation accuracy comes at epoch 97–100 of 100, so it underfits within the official training budget. Part of the gap may come from the solver (see above) and from the official settings that `KuramotoGNN` does not have (batch normalization after the encoder, query and key weights initialized to 10⁻⁵, and ODE early stopping up to 3T; each result records them, along with a limit on the number of function evaluations). The mapping also differs in training: with the adjoint method, which the official ogbn-arxiv setting uses, the official code passes no `adjoint_params` to `odeint_adjoint`, so its attention weights, computed before the solve, give no gradient to the query and key weights. `KuramotoConv` passes them, so our model trains the query and key weights where the official code does not (see [The adjoint method in the official code](#the-adjoint-method-in-the-official-code)).
* With the paper equation (the layer defaults), KuramotoGNN reaches 66.91 ± 0.49% (seeds 0–2, V100, job M; 5.4 GiB peak GPU memory and 2.6 s per epoch), one point above the official options, again with its best validation accuracy at epoch 98–100.
* **The paper's solver.** With the explicit Euler method at step size 0.1, forward and in the adjoint pass (80 steps each way at T = 8), the paper equation reaches 66.55 ± 0.46% (seeds 0–2, RTX 2080 Ti, job Q; 4.9 GiB peak GPU memory and 6.5 s per epoch, about twice the time of `dopri5` on the same GPU type), 0.36 points below `dopri5`, less than the spread over seeds. The official options reach 65.65 ± 0.45% (seeds 0–2, V100 and L40S, job Q; 9.2 GiB, 6.4–6.7 s per epoch), against 65.93 ± 0.97% with `dopri5`. Both still select one of their last epochs (100, and 97–100 for the official options). The solver therefore does not explain the gap to Table 9.
* **The training budget.** With 500 epochs (patience 100, `dopri5` as stored), the paper equation reaches 69.99 ± 0.22% (seeds 0–2, RTX 2080 Ti, job Q; 5.4 GiB, 3.3 s per epoch), the 69.87 ± 0.2% of Table 9 within the spread over seeds. Its best validation accuracy comes at epochs 439–497, so it is still improving near 500 epochs, and its training accuracy (72.9%) now exceeds its validation accuracy (70.7%). We did not run the official options for 500 epochs.
* **Equal budgets.** With the same number of epochs, KuramotoGNN with the paper equation is ahead of the 2-layer GCN of the same width: by 1.4 points with 500 epochs (69.99% vs. 68.59%, job L) and by 6.6 points with 100 (66.91% vs. 60.29%). The baselines use the optimizer and dropout settings tuned for KuramotoGNN, and the OGB paper's 3-layer GCN with 256 channels reaches 71.74%, so these runs compare architectures under one set of hyperparameters, not tuned models.

## `KuramotoConv` as a Kuramoto simulator

```bash
python system_identification.py --out results/sysid/system_identification.json --fig results/sysid/system_identification.png
```

With `attention=False`, `KuramotoConv` integrates the classical Kuramoto model dx_i/dt = ω_i + Σ_j a_ij sin(x_j − x_i) with the given edge weights a_ij, and gradients flow through the solver to the weights, the frequencies and the initial phases.
[`system_identification.py`](system_identification.py) uses it as a differentiable simulator (RK4, float64, CPU, 46 s in job J), with natural frequencies drawn from a standard normal distribution. The observed trajectories are simulated with the same model and solver that is then fitted, so the fits below show recovery under matched conditions, without held-out trajectories:

* **Synchronization transition.** The order parameter r = |mean_j exp(i x_j)|, averaged over the second half of a run to t = 40, rises from 0.058 at K = 0 to 0.998 at K = 2 on an Erdős–Rényi graph (200 nodes, 1,037 edges), first exceeding 0.5 at K = 0.2 on the grid of K values (0.215 at K = 0.15, 0.738 at K = 0.2). On KarateClub (34 nodes, 78 edges), it rises from 0.219 to 0.960 and first exceeds 0.5 at K = 0.5 (0.460 at K = 0.4, 0.507 at K = 0.5).
* **Coupling strength.** From the initial phases and 10 later observations (every 0.2 time units) of 3 trajectories on KarateClub with K* = 0.5 and known natural frequencies, 80 Adam steps from K = 0.1 recover K = 0.489 (2.2% error). With Gaussian noise added to the initial and the observed phases (one noise draw, scaled to each standard deviation, and one seed), the estimates were lower in this run: 0.470, 0.455 and 0.435 at standard deviations 0.05, 0.1 and 0.2 (6.1%, 9.0% and 12.9% error). Job R repeated this fit for seeds 0–29, each with new natural frequencies, initial phases and noise draws (`--parts coupling --seed s`); seed 0 reproduces the run above. That seed is the worst case without noise: over the 30 seeds, the noise-free estimates lie between 0.489 and 0.506 (mean 0.4997 ± 0.0049, sample std). Noise mainly widens the spread of the estimates (sample std 0.020, 0.032 and 0.056 at the three noise levels). Their mean is lower than K* by 0.3%, 0.6% and 3.3% (at standard deviation 0.2, by 1.6 standard errors of the mean), and they decrease with every step of the noise level in only 12 of the 30 seeds. The steady decrease of the single run above is therefore mostly a property of that seed.
* **Edge weights.** From 16 trajectories with 5 observations each and known natural frequencies, 200 Adam steps recover all 78 edge weights of KarateClub (softplus parametrization, tied across both directions of an edge) with correlation 0.99999 and relative L2 error 0.14%, and at most 1.86% on any single edge.

These are synthetic demonstrations, with one seed (30 for the coupling strength) and no other inverse method. KarateClub supplies a real topology, but its simulated phases are not observations of real dynamics. [Held-out trajectory prediction](#held-out-trajectory-prediction) adds an independent solver, held-out trajectories, five seeds and a regression baseline; its data still come from the Kuramoto model, not from measured oscillators.

## Held-out trajectory prediction

```bash
python trajectory_prediction.py --out results/heldout/trajectory_prediction.json --fig results/heldout/trajectory_prediction.png
python paired_stats.py --preset heldout
```

[`trajectory_prediction.py`](trajectory_prediction.py) tests whether parameters fitted through `KuramotoConv` predict trajectories that the fit has not seen, from data that a different solver generated, and compares the fit with an inverse method that does not use `KuramotoConv` (float64, CPU, 4 threads, 65 minutes in job Q; [`results/sherlock_Q/results/heldout2`](results/sherlock_Q/results/heldout2), with the JSON gzipped). A first run (`results/sherlock_Q/heldout.log`) scored only the noisy start, where the oracle sometimes did worse than the fitted models; it was cancelled after 33 of the 120 entries, and the run reported here adds the clean start, with the same settings and seeds (its 33 noisy-start results are identical to the first run's):

* **Ground truth.** The trajectories of dx_i/dt = ω_i + Σ_j a_ij sin(x_j − x_i) come from SciPy's `solve_ivp` (DOP853, relative tolerance 10⁻¹⁰, absolute tolerance 10⁻¹²) with a right-hand side written in NumPy, without `KuramotoConv` or `torchdiffeq`.
* **Graphs and tasks.** Erdős–Rényi graphs (50 nodes, p = 0.1), two-block stochastic block models (2 × 25 nodes, p_in = 0.2, p_out = 0.02) and KarateClub (34 nodes, 78 edges), with natural frequencies ω_i ~ N(0, 1). The `global` task fits one coupling strength K on the unweighted graph (K* = 0.5), the `edges` task one weight per undirected edge (a_uv* = K* u_uv with u_uv ~ U(0.5, 1.5)). Both tasks also fit the natural frequencies, and both know the graph.
* **Data.** 8 training trajectories from random initial phases, observed every 0.2 time units up to t = 4. Gaussian noise of standard deviation σ ∈ {0, 0.05, 0.1, 0.2} is added to every observed phase, the initial one included. 8 test trajectories start from other random initial phases and are scored at the same observation interval up to t = 8: t ∈ (0, 4] is the time span of training ("interpolation"), t ∈ (4, 8] lies beyond it ("extrapolation"). Seeds 0–4 draw the graph (except KarateClub), the frequencies, the weights, the initial phases and the noise, so each method makes 120 fits (3 graph families × 2 tasks × 4 noise levels × 5 seeds).
* **Gradient fit.** `KuramotoConv` with `attention=False` and RK4, trained by multiple shooting: from every observation, it predicts the next 5, with the loss mean(1 − cos(x̂ − x)), for 300 Adam steps (learning rate 0.05, cosine schedule), starting from K = 0.1 (or edge weights 0.1, softplus parametrization) and ω_i equal to the mean finite-difference velocity of node i. The step size, 0.1, 0.067 or 0.05, is the largest of the form 0.2/n that is at most 0.1 and keeps h · max_i Σ_j a*_ij ≤ 0.5. It uses the true coupling, but only to choose the step: with the true parameters, RK4 at this step and DOP853 differ by at most 4.5 × 10⁻⁴ rad over [0, 8] (seed 0). Each fit takes 21–37 s.
* **Regression baseline.** Least squares on finite differences (Tokuda et al., PRL 2007): the velocity (x(t + 0.2) − x(t)) / 0.2 of each observation interval is regressed on ω_i and on sin(x_j − x_i) at the interval's midpoint, over the edges of the known graph. This is one linear least-squares problem (0.01–0.3 s). Its predictions integrate the estimate with DOP853, with negative weights set to zero (3 of all estimated weights, at σ = 0.2).
* **Null models.** `uncoupled` has no coupling, and each node's frequency is its mean finite-difference velocity over the training observations (the gradient fit's initial value). `oracle` uses the true parameters, integrated like the gradient fit (RK4 at the same step).
* **Scores.** The mean of 1 − cos(x̂_i(t) − x_i(t)) over nodes, test trajectories and observation times of each window. Each method predicts twice with the same parameters: from the noisy observed initial phases, as a user would, and from the noise-free ones (clean start). From a clean start, the error comes from the parameters alone, and for the oracle only from the discretization error of RK4 (below 10⁻⁷, which the figure draws at its floor).

Means over 3 graph families × 5 seeds; differences paired by graph and seed, with their 95% t confidence interval (`paired_stats.py --preset heldout`, which also prints each graph family and the interpolation window). Errors are 1 − cos, from a clean start unless marked; parameter errors are relative errors in %, of K for `global` and the relative L2 error of the edge weights for `edges`:

| Task | σ | Extrap. error, gradient | Extrap. error, regression | Gradient − regression [95% CI] | Gradient lower | Parameter error %, gradient / regression | Noisy start: gradient / oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `global` | 0 | 0.0000 | 0.0029 | −0.0029 [−0.0060, +0.0002] | 15 / 15 | 0.0002 / 1.27 | 0.0000 / 0.0000 |
| | 0.05 | 0.0143 | 0.0144 | −0.0001 [−0.0122, +0.0120] | 9 / 15 | 0.29 / 2.40 | 0.0498 / 0.0424 |
| | 0.1 | 0.0282 | 0.0298 | −0.0016 [−0.0227, +0.0194] | 7 / 15 | 0.61 / 5.58 | 0.0854 / 0.0742 |
| | 0.2 | 0.0542 | 0.0805 | −0.0263 [−0.0551, +0.0024] | 12 / 15 | 1.39 / 16.26 | 0.1499 / 0.1568 |
| `edges` | 0 | 0.0065 | 0.0033 | +0.0032 [−0.0103, +0.0167] | 14 / 15 | 0.60 / 1.52 | 0.0065 / 0.0000 |
| | 0.05 | 0.0317 | 0.0272 | +0.0045 [−0.0041, +0.0132] | 8 / 15 | 4.96 / 5.25 | 0.0692 / 0.0448 |
| | 0.1 | 0.0577 | 0.0684 | −0.0107 [−0.0318, +0.0103] | 7 / 15 | 10.43 / 11.70 | 0.1191 / 0.0799 |
| | 0.2 | 0.1199 | 0.1734 | −0.0535 [−0.1227, +0.0156] | 9 / 15 | 23.33 / 27.84 | 0.2218 / 0.1723 |

![Held-out trajectory prediction](results/sherlock_Q/results/heldout2/trajectory_prediction.png)

The figure shows, per task (rows), the error over time on Erdős–Rényi graphs at σ = 0.1 from a clean and from a noisy start (first two columns; bands span the 5 seeds, the dotted line marks the end of the training window), and the clean-start extrapolation error against σ for each graph family.

* **The coupling matters, and both fits capture it.** The uncoupled model's extrapolation error is 0.72–1.02 on every fit (mean 0.87 for `global` and 0.85 for `edges`), against at most 0.32 for the fitted models.
* **Noise-free observations.** On the `global` task at σ = 0, the gradient fit recovers K and ω to within 0.001% and extrapolates with error below 10⁻⁷. On the `edges` task, all but one of its fits extrapolate with error below 0.0025. The exception, KarateClub with seed 0, extrapolates with error 0.092, although its weights correlate with the true ones at r = 0.998 (2.1% L2 error) and its training loss is 1.6 × 10⁻⁶: a small parameter error that grows beyond the training window. The regression, which differentiates the observations with a finite step, has parameter errors of 1.0–1.5% on average even without noise, and extrapolation errors from 6 × 10⁻⁵ to 0.021. The gradient fit extrapolates better in 15 of 15 (`global`) and 14 of 15 (`edges`) of these noise-free pairs (exact Wilcoxon p = 6 × 10⁻⁵ and 0.008), although the t intervals include zero (because of the spread across graph families and, for `edges`, the KarateClub fit).
* **Parameters under noise.** The gradient fit recovers the coupling strength much better than the regression, in all 15 paired fits at every noise level (at σ = 0.2, 1.4% vs. 16.3% error; exact Wilcoxon p = 6 × 10⁻⁵), and the natural frequencies better as well (6.5% vs. 10.6% at σ = 0.2 on this task). The regression's coupling estimate shrinks as the noise grows (mean K = 0.494, 0.488, 0.472 and 0.419 at σ = 0 to 0.2, with K* = 0.5), as expected when noise enters the regressors (errors-in-variables bias), while the gradient fit stays at 0.500–0.502. For the edge weights, the gradient fit is better at σ = 0.1 (13 of 15 fits, paired t p = 0.009) and σ = 0.2 (11 of 15, p = 0.001), but not distinguishable from the regression at σ = 0.05.
* **Held-out trajectories.** With noisy observations, the better parameters do not give significantly better extrapolation. From a clean start, the gradient fit extrapolates with a lower mean error than the regression at σ = 0.2 on both tasks, but at every σ ≥ 0.05 the paired 95% confidence intervals include zero, pooled and for each graph family, the pooled exact Wilcoxon tests give p ≥ 0.12, and at σ = 0.05 the regression is as good or slightly better. Over the interpolation window, the gradient fit is better at σ = 0.2 (−0.011 [−0.017, −0.005] for `global`, −0.020 [−0.036, −0.003] for `edges`), not at σ = 0.05 or 0.1. So the fit through `KuramotoConv` shows no advantage in extrapolation over an established inverse method in this design, despite its better parameters; with 15 pairs, the comparison cannot rule out differences of a few hundredths either way.
* **Noisy start.** From the noisy observed initial phases, the error of every method, the oracle included, grows with σ (oracle: 0.042–0.172 for σ = 0.05–0.2), so this score mainly measures how sensitive these partially synchronized networks are to their initial phases. On the `edges` task, both fits are worse than the oracle at every σ > 0 (by 0.017–0.069, paired t p ≤ 0.036); on the `global` task, the paired t-tests do not distinguish them from it (p ≥ 0.07).
* **Limits.** All trajectories come from the Kuramoto model on a known graph: the fits do not have to find the edges, and nothing here involves measured oscillators. With 5 seeds, a comparison within one graph family has little power (the exact Wilcoxon test cannot go below p = 0.0625).

## Paired statistics

```bash
python paired_stats.py --preset webkb
python paired_stats.py --preset cora_official
python paired_stats.py --preset ablation
python paired_stats.py --preset heldout
python paired_stats.py --preset files --a $file:kuramoto --b $file:mlp --margin 2  # any per-split results of other_datasets.py
```

[`paired_stats.py`](paired_stats.py) reads the per-split results of the runs above (the JSON records that the scripts print to their logs, the per-split lines of `compare_official.py` and the ablation results) and compares two configurations over the splits they share. It reports the mean difference with its 95% t confidence interval, the paired t-test, the exact Wilcoxon signed-rank test, the number of splits each configuration wins, and a TOST equivalence test (two one-sided paired t-tests) for a stated margin. It also compares one configuration with a number that the paper reports, treating that number as fixed. A difference that is not significant is no evidence of equivalence; we call two configurations equivalent only when TOST rejects at α = 0.05. The script needs only NumPy and SciPy and runs in a second. Its results are quoted in the ablation, Cora, WebKB and held-out prediction sections above:
* `cora_official`: with the official options (T = 8, K = 0.9), the official code and our implementation are equivalent within ±1 point on the same 10 splits. At the paper's setting (T = 12, K = 1), the official code and our paper equation, two different equations, are equivalent in accuracy within ±1 point.
* `ablation`: it reproduces the Δ column and the split counts of the ablation table exactly.
* `webkb`: on WebKB, 10 splits resolve neither the gap to the paper nor the difference from the MLP.
* `heldout`: it pairs the methods of `trajectory_prediction.py` by graph and seed, for each task and noise level, and prints the errors with 4 digits (TOST margins of ±0.01 in 1 − cos and ±1 point for the parameter errors in %, chosen for this report).

## Validation of the submission

Jobs A–H checked the PR files at `ab160ff54`, which jobs A–H ran (jobs J–N ran `8b3c02a33`). Job I checked `8b3c02a33`, which annotates the two new modules for strict `mypy`, and job O checked `24e49ee11`, which differs from `e0cd40a4e` only in the line wrapping of the help text of the example's `--sparse` option (`e0cd40a4e` rewords a paragraph of the `KuramotoConv` docstring and that help text; see Code version). Job Q checked `4fe7a74ed`, job Q2 `08ad2b28d`, the validation job of job S (55243430) `8145167d1`, job W `44530c8e7`, job Z `25e47d72c`, job Z2 `cc5a7d466`, job Z3 `d6a2db7da`, job Z3b `328874e26`, job Z4 `bf0110fdf`, job Z5 `892293071` and job Z6 `529962bbc`:

| Check | Job | Result |
| --- | --- | --- |
| Code blocks of the blog post ([`snippet_test.py`](snippet_test.py); the installation block is skipped since it is run separately) | A | passed |
| The same check on the revised blog post, which adds the line `pip install scipy` to the installation block and a code block (`dopri5` with the adjoint, the `omega` argument, `attention=False` on a CSR matrix) | H | passed, on the revision of the blog at that time; the blog has been revised since, and job R checks its current code blocks |
| The code blocks of the blog post at `369786faa` (the `blog` branch when job R ran), against `08ad2b28d`, with the stricter [`snippet_test.py`](snippet_test.py) of job R: every line of an excerpt headed by a method of `KuramotoConv` must occur in that method's source, the parameters of each excerpted `def` line must match, and the two runnable blocks must give the shapes that the blog states; a missing line fails the check. The blog's example command (`--dataset Cora`), on CPU | R | passed: all excerpt lines found, the parameters match, both runnable blocks give the stated shapes and a finite gradient (the installation block is skipped). The example reaches 81.4% test accuracy after 200 epochs (0.35 s/epoch on 4 CPU threads) |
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
| The checks of job I on `24e49ee11`, the head at the time, before its yapf formatting: `mypy` as in `linting.yml` and with strict settings, the tests with and without `torch_sparse`, the example, the documentation build, `sparse_tensor_check.py`, `sparse_conditioning_check.py` and the hook tools from offline wheels | O | the same results as in job I (the same 9 `mypy` errors in both trees, none from the PR; 45 tests passed twice; the same 14 documentation warnings in both trees; the sparse comparisons themselves differ from job I only in the last digits, while the perturbed-input `edge_index` controls vary more, one gradient difference from 1e-9 to 9e-12), except that `yapf` asked to wrap the new help text of the example's `--sparse` option differently. `e0cd40a4e` applies `yapf`'s formatting; `yapf` 0.43.0, run from the same wheel on a local machine, then passes on both changed files and reports the old formatting as job O did |
| The checks of job O on `4fe7a74ed`, with `pre-commit` on the PR files as in job J | Q | the same results as in job O: the same 9 `mypy` errors in both trees, none from the PR; strict `mypy` without issues, with and without `torch_sparse`; 46 tests passed twice (including the rewritten test of the shortened last step); the same 14 documentation warnings in both trees, none in the PR's files; the sparse comparisons as in jobs F, G and I; the example runs with `edge_index` and with `--sparse` (73.5% and 63.8% after 5 epochs; it fixes no seed, and jobs I and O gave 73.1–77.3%); `pre-commit` passed all hooks and changed no file; the offline hook tools as in job I, with the same `isort` false positive. The step meant to run `pyupgrade` and the fixers of `pre-commit-hooks` from offline wheels passed its file list on separate lines, so only the first file reached each tool; the `pre-commit` run covers those hooks, and job Q2 fixes the step |
| The checks of job Q on `08ad2b28d`, then the head, with the offline fixer step repaired | Q2 | the same results as in job Q: the same 9 `mypy` errors in both trees, none from the PR; strict `mypy` without issues, with and without `torch_sparse`; 53 tests passed twice (46 in job Q; the difference is the new tests of `b581d4d16`); the same 14 documentation warnings in both trees, none in the PR's files; the sparse comparisons as in jobs F, G and I; the example runs with `edge_index` and with `--sparse` (70.5% and 65.6% after 5 epochs, without a fixed seed); `pre-commit` passed all hooks and changed no file; the offline hook tools as in job I, with the same `isort` false positive, and `pyupgrade` and the fixers of `pre-commit-hooks` changed no file |
| The checks of job Q2 on `8145167d1`, the PR head before its CHANGELOG-only commit `0ce779764` (validation job 55243430 of job S, on a CPU node with 4 threads) | S | the same results as in job Q2: the same 9 `mypy` errors in both trees, none from the PR; strict `mypy` without issues, with and without `torch_sparse`; 60 tests passed twice (53 in job Q2; the difference is the new tests of `8145167d1`); no documentation warnings that the base lacks, none in the PR's files; `sparse_tensor_check.py` as in jobs F, G and I (the same 5 comparisons miss its threshold, by the same amounts as in job Q2); the example runs with `edge_index` and with `--sparse` (81.0% and 74.2% after 5 epochs, without a fixed seed); `pre-commit` passed all hooks and changed no file; the offline hook tools as in job Q2, with the same `isort` false positive. `sparse_conditioning_check.py` first stopped with a `TypeError`, since it called `edge_updater` without the new `batch` argument. `23eef9427` passes `batch=None`, and job 55284731 re-ran the `torch_sparse` path with it, with the same modules and build ([`results/sherlock_S/validate3`](results/sherlock_S/validate3)): 60 tests passed with `torch_sparse`, `sparse_tensor_check.py` missed the same 5 comparisons, and `sparse_conditioning_check.py` gave the same picture as in job G (see below). The 5 cases are those in which a node's coupling coefficients sum to far more than one (34.8 with attention normalized over source nodes, 87.6 with random edge weights); with RK4 at step size 1, sparse inputs differ from `edge_index` inputs by up to 2 × 10⁻⁹ and 2 × 10⁻⁶, as much as the `edge_index` output itself changes under a relative input perturbation of 10⁻¹⁵ (1 × 10⁻⁹ and 2 × 10⁻⁶), and with one Euler step or RK4 at step size 0.02 all differences are below 3 × 10⁻¹⁵ |
| The code blocks of the final blog post (`6e394490c`; `ef1549090` only adds the PR link and the Medium version) against `8145167d1`, with [`snippet_test.py`](snippet_test.py); the blog's example; and its installation block as written, from a fresh clone of the public `kuramoto-gnn` branch in a new virtual environment, with PyTorch, NumPy and SciPy from the Sherlock modules (job 55289040) | V | passed: every excerpt line is found and both runnable blocks give the stated shapes (`SNIPPETS PASSED`); the example reaches 82.0% test accuracy after 200 epochs, and 82.6% from the fresh installation, which downloads Cora; `pip install -e .`, `pip install scipy` and `pip install torchdiffeq` succeed. A first attempt at the installation step (job 55288535) failed because its script had removed the modules' packages from the environment (`No module named 'torch'`); see [`results/sherlock_V`](results/sherlock_V) |
| The checks of job S on `44530c8e7` (batch job 55311503), its `torch_sparse` rerun with the check scripts of this branch (55315204), and the code blocks of the blog post at `987415195` against `44530c8e7` with [`snippet_test.py`](snippet_test.py), with the blog's example (55312220) | W | the same results as in job S: the same 9 `mypy` errors in both trees, none from the PR; strict `mypy` without issues, with and without `torch_sparse`; 63 tests passed twice (60 in job S; the difference is the new tests of `44530c8e7`); no documentation warnings that the base lacks, none in the PR's files; `sparse_tensor_check.py` as in job S (the same 5 comparisons miss its threshold, by the same amounts up to the last digit); `sparse_conditioning_check.py` as in job S's rerun; `pre-commit` passed all hooks and changed no file; the offline hook tools as in job S, with the same `isort` false positive. Two runs of the example with `--seed 0` on the CPU log identical epochs, and `--epochs 0` and an unknown `--dataset` are rejected. The blog's code blocks pass (`SNIPPETS PASSED`), and its example reaches 82.4% after 200 epochs. In the first run, `sparse_conditioning_check.py` stopped with a `TypeError` because the bundle had an old copy of the script; see [`results/sherlock_W`](results/sherlock_W/README.md) |
| The checks of job W on `25e47d72c` (batch job 55364086), with four more: the oscillator example, the example's `--sparse-backend` option, the PyG imports of this branch's scripts ([`benchmark_imports_check.py`](benchmark_imports_check.py)) and duplicate edges in the experiments' graphs ([`duplicate_edge_check.py`](duplicate_edge_check.py)); the tests on an A30 GPU slice, branch coverage and the CI workflow's YAML (interactive job 55364377); the code blocks, tutorial notebook ([`nb_run.py`](nb_run.py)) and example of the blog post at `d569a28fb` against `25e47d72c` (55364378); PyG's test suite as CI selects it, on the PR tree and on `ea2c5f62d` (55364376) | Z | the same results as in job W: the same 9 `mypy` errors in both trees, none from the PR; strict `mypy` without issues, with and without `torch_sparse`; no documentation warnings that the base lacks, none in the PR's files; `pre-commit` passed all hooks and changed no file; the same `isort` false positive; `sparse_tensor_check.py` as in jobs S and W (the same 5 comparisons miss its threshold, by 2e-9 to 2e-6; some amounts differ from job W's in the second digit, consistent with the analysis below: RK4 with step 1 amplifies rounding differences in these cases). Tests: 205 passed and 12 skipped (the `SparseTensor` cases) without `torch_sparse`, 217 passed with it; on the GPU 220 passed, including 15 cases on `cuda:0` (9 of them reduced precision and autocast). Branch coverage: 99% of `kuramoto_conv.py` (2 of 340 statements missed) and 100% of `kuramoto_gnn.py`. The example is deterministic with `--seed 0`, rejects invalid options with exit code 2, and after 200 epochs restores a model with 81.6% test accuracy on the GPU and 81.5% on the CPU; the oscillator example recovers a coupling of 1.5038 for a true 1.5. The 61 PyG names that the 26 scripts here import exist, and no graph of the experiments has duplicate edges. The blog's code blocks pass (`SNIPPETS PASSED`), the Medium version has the same code blocks, the notebook passes (`NOTEBOOK PASSED`), and the blog's example reaches 81.8%. The test suite reached its 135-minute limit on both trees at the same test; of the 5,132 tests that finished on both, none fails on the PR tree only, and the same 3 fail on both. See [`results/sherlock_Z`](results/sherlock_Z/README.md) |
| The checks of job Z on `cc5a7d466`, except PyG's test suite (the commits since `25e47d72c` change no module outside `torch_geometric/contrib`), with the blog post at `a70c86b86`: [`snippet_test.py`](snippet_test.py) and [`nb_run.py`](nb_run.py) with `--branch kuramoto-gnn` check that the post and the notebook install the `kuramoto-gnn` branch and contain no commit hash, and the job checks that the public branch points to `cc5a7d466` | Z2 | the same results as in job Z, with every validation step's exit code as in job Z: no new `mypy` errors or documentation warnings; strict `mypy` without issues, with and without `torch_sparse`; `pre-commit` passed; `sparse_tensor_check.py` as in job Z. Tests: 214 passed and 12 skipped without `torch_sparse`, 226 passed with it; on the GPU 229 passed, including the 15 cases on `cuda:0` (9 of them reduced precision and autocast, which run the new float32 scores); the 9 new overflow tests pass. Branch coverage: 99% of `kuramoto_conv.py` (the same 2 statements missed as in job Z) and 100% of `kuramoto_gnn.py`. The examples give the outputs of job Z, without job Z's `UserWarning` in the oscillator example. The blog's 11 code blocks pass (`SNIPPETS PASSED`), the public `kuramoto-gnn` branch pointed to `cc5a7d466`, the notebook passes (`NOTEBOOK PASSED`), and the blog's example reaches 82.1%. The post's previous revision `7a0a057ba`, which pinned `cc5a7d466`, passed the same checks. See [`results/sherlock_Z2`](results/sherlock_Z2/README.md) |
| The checks of job Z2 on `d6a2db7da`, without the blog check (it needs the code under test on the public branch) | Z3 | the same results as in job Z2, with every validation step's exit code as in job Z2: no new `mypy` errors or documentation warnings; strict `mypy` without issues, with and without `torch_sparse`; `pre-commit` passed; `sparse_tensor_check.py` as in job Z (the same 5 comparisons miss its threshold, by the same amounts as in job Z, also on an `sh02` node). Tests: 216 passed and 12 skipped without `torch_sparse`, 228 passed with it; on the GPU 239 passed, including 23 cases on `cuda:0` (the attention-overflow tests now also run there; 9 of the cases are reduced precision and autocast). Branch coverage: 99% of `kuramoto_conv.py` (the same 2 statements missed as in job Z2) and 100% of `kuramoto_gnn.py`. The seeded examples and the oscillator example give the outputs of job Z2. See [`results/sherlock_Z3`](results/sherlock_Z3/README.md) |
| The checks of job Z3 on `328874e26` (r8), with job Z2's blog check on the blog post at `4f2d7b797` | Z3b | the same results as in job Z3, with every validation step's exit code as in job Z3: no new `mypy` errors or documentation warnings; strict `mypy` without issues, with and without `torch_sparse`; `pre-commit` passed; `sparse_tensor_check.py` misses its threshold in the same 5 comparisons, by 2e-9 to 2e-6 (two amounts differ from job Z3's in the second digit; of the code that the four commits change, these comparisons run only the copy of `solver_kwargs` and `alpha.to(x.dtype)`, which leaves float64 coefficients unchanged). The same tests as in job Z3 pass: 216 and 12 skipped without `torch_sparse`, 228 with it, 239 on the GPU with 23 cases on `cuda:0`. Branch coverage: 99% of `kuramoto_conv.py` (the same 2 statements missed) and 100% of `kuramoto_gnn.py`. The seeded examples give the outputs of jobs Z, Z2 and Z3. The blog's 11 code blocks pass (`SNIPPETS PASSED`) with the numbers of job Z2, the public `kuramoto-gnn` branch pointed to `328874e26`, the notebook passes (`NOTEBOOK PASSED`), and the blog's example reaches 82.3%. See [`results/sherlock_Z3b`](results/sherlock_Z3b/README.md) |
| The checks of job Z3b on `bf0110fdf` (r9), with job Z3b's blog check on the blog post at `f743ee69a`, and four more steps for the example's new options: a run with `--adjoint`, whose first epoch must log the training loss of the seeded run without it, and a run with `--checkpoint`, whose file [`reload_check.py`](reload_check.py) reloads as the example's docstring shows | Z4 | the same results as in job Z3b, with every validation step's exit code as in job Z3b: no new `mypy` errors or documentation warnings; strict `mypy` without issues, with and without `torch_sparse`; `pre-commit` passed; `sparse_tensor_check.py` misses its threshold in the same 5 comparisons, by 2e-9 to 2e-6 (one amount differs from job Z3b's in the second digit; the layer code differs from `328874e26` only in docstrings). The same tests as in job Z3b pass: 216 and 12 skipped without `torch_sparse`, 228 with it, 239 on the GPU with 23 cases on `cuda:0`. Branch coverage: 99% of `kuramoto_conv.py` (the same 2 statements missed) and 100% of `kuramoto_gnn.py`. The seeded examples give the outputs of jobs Z to Z3b. With `--adjoint`, the first epoch logs the same loss as without it, and 200 epochs on the GPU reach a test accuracy of 81.6%; the reloaded checkpoint reproduces the logged accuracies. The blog's 11 code blocks pass (`SNIPPETS PASSED`), the public `kuramoto-gnn` branch pointed to `bf0110fdf`, the notebook passes (`NOTEBOOK PASSED`) with the numbers of job Z3b, and the blog's example reaches 82.3%. See [`results/sherlock_Z4`](results/sherlock_Z4/README.md) |
| The checks of job Z4 on `892293071`, with the updated [`reload_check.py`](reload_check.py) (`map_location='cpu'`, `model.eval()`), a checkpoint saved on the GPU and reloaded on the CPU with the GPU hidden, and the PR body's Python blocks ([`pr_body_snippets.py`](pr_body_snippets.py)) on the PR tree and after its install command in a fresh virtual environment; after the blog post changed, job Z4's blog check on the blog post at `59019f01e`, with the simulator block optional in [`snippet_test.py`](snippet_test.py) | Z5 | the same results as in job Z4, with every validation step's exit code as in job Z4: no new `mypy` errors or documentation warnings; strict `mypy` without issues, with and without `torch_sparse`; `pre-commit` passed; `sparse_tensor_check.py` misses its threshold in the same 5 comparisons, by 2e-9 to 2e-6. The same tests pass: 216 and 12 skipped without `torch_sparse`, 228 with it, 239 on the GPU with 23 cases on `cuda:0`. Branch coverage: 99% of `kuramoto_conv.py` (the same 2 statements missed) and 100% of `kuramoto_gnn.py`. The seeded examples give the outputs of job Z4. The reloaded CPU checkpoint reproduces the logged accuracies, and the GPU checkpoint loads on the CPU and gives its logged accuracies (Val 0.808, Test 0.812). The PR body's three Python blocks pass on the PR tree and with the installed package; the install ran before the push and resolved the branch to `bf0110fdf`, which differs only in docstrings. The blog's 8 code blocks pass (`SNIPPETS PASSED`), the public `kuramoto-gnn` branch pointed to `892293071`, the notebook passes (`NOTEBOOK PASSED`) with the numbers of job Z4, and the blog's example reaches 81.5%. See [`results/sherlock_Z5`](results/sherlock_Z5/README.md) |
| The checks of job Z5 on `529962bbc` (r11), the final code, with the PR body steps on the r11 body (the same Python blocks and install command), and the steps of the PR's CI workflow (`testing_kuramoto.yml`) in the environment of PyG's setup action: Python 3.10, PyTorch 2.12.0 (CPU), `pyg-lib`, `torch_sparse` and `torchdiffeq`, installed with `uv` in a `python:3.10` container; after the push, job Z5's blog check against `529962bbc` | Z6 | the same results as in job Z5, with every validation step's exit code as in job Z5: no new `mypy` errors or documentation warnings; strict `mypy` without issues, with and without `torch_sparse`; `pre-commit` passed; `sparse_tensor_check.py` misses its threshold in the same 5 comparisons, by the same amounts. The same tests pass: 216 and 12 skipped without `torch_sparse`, 228 with it, 239 on the GPU with 23 cases on `cuda:0`. Branch coverage: 99% of `kuramoto_conv.py` (the same 2 statements missed) and 100% of `kuramoto_gnn.py`. The seeded examples give the outputs of job Z5, which the examples' docstrings now record. The PR body's three Python blocks pass on the PR tree and with the installed package; the install ran before the push and resolved the branch to `892293071`, which differs only in documentation. In the setup action's environment, all 228 tests pass (none skipped) and the workflow's example commands run; a first run in the `python:3.10-slim` image, which has no C++ compiler, failed only `test_compile_kuramoto_conv`. The blog's 8 code blocks pass, the public `kuramoto-gnn` branch pointed to `529962bbc`, the notebook passes with the numbers of job Z5, and the blog's example (unseeded) reaches 82.2%. See [`results/sherlock_Z6`](results/sherlock_Z6/README.md) |
| The checks of job Z6 on `d45b4dde6` (r12: reorganized docstrings, the example's `--device` option, a relative tolerance in `test_kuramoto_conv_device_adaptive`), with the example's `--device` option and the docstring examples ([`docstring_snippets.py`](docstring_snippets.py)); the tests 20 times with different random inputs ([`seed_plugin.py`](seed_plugin.py)) on `529962bbc`, and the changed test 20 times on `d45b4dde6`; the tests in PyG's setup-action environment with `torchdiffeq` (the PR's workflow), without it (PyG's regular `Testing` environment) and with PyTorch and `.[test]` only; the PR body's two install blocks in bare `python:3.12` containers, from the tree and, after the push, from GitHub; after the push, job Z6's blog check on the blog post at `d294c4298`; and a benchmark on Cora and PubMed ([`final_benchmark.py`](final_benchmark.py)) | Z7 | the same results as in job Z6, with every shared validation step's exit code as in job Z6 and the new steps passing: no new `mypy` errors or documentation warnings; strict `mypy` without issues; `pre-commit` passed; `sparse_tensor_check.py` misses its threshold in the same 5 comparisons. The same tests pass: 216 and 12 skipped without `torch_sparse`, 228 with it, 239 on the GPU with 23 cases on `cuda:0`; branch coverage 99% and 100%. `--device cpu` on a GPU node gives the epochs of the CPU run, and the docstring examples pass. Seed sweep: all 20 seeds pass on the CPU; on the GPU, 19 of 20 pass on `529962bbc` and with seed 4 one adjoint gradient of `test_kuramoto_conv_device_adaptive` misses its absolute tolerance; with the relative tolerance of `d45b4dde6`, that test passes with all 20 seeds. CI environments: 228 passed with `torchdiffeq`, none skipped; 193 passed and 35 skipped without it; 187 passed and 41 skipped with PyTorch and `.[test]` only; the examples run, and `--adjoint` without `torchdiffeq` stops with the intended `ImportError`. Clean installs: both blocks and the PR body's Python blocks pass, from the tree and from GitHub (cloned at `d45b4dde6`). Benchmark (5 seeds, test accuracy on Cora / PubMed): MLP 59.2 / 72.6, GCN 82.6 / 79.4, GAT 82.4 / 77.5, KuramotoGNN 81.9 / 79.2, K = 0 56.7 / 72.0, with a KuramotoGNN training step 11× / 39× as long as GCN's. The blog's 13 code blocks pass, the public `kuramoto-gnn` branch pointed to `d45b4dde6`, the notebook passes, and the blog's example (unseeded) reaches 82.0%. See [`results/sherlock_Z7`](results/sherlock_Z7/README.md) |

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
* PyTorch and SciPy come from Sherlock's modules rather than from pip, also in the fresh venv of the installation check, where the module SciPy stands in for `pip install scipy`. Every other package is installed by pip, offline from wheels downloaded before the job, except for `pre-commit`, which jobs B, I, O, Q and Q2 installed from PyPI and which in jobs B, J, Q and Q2 also downloaded its hook environments from GitHub.
* `torch_scatter` and `torch_sparse` are built from source (CPU only; commits in `results/sherlock_F/versions.log`), since PyG's wheels need glibc 2.32. CI installs PyG's wheels instead.
* `mypy` runs with a copy of `pyproject.toml` without `install_types` and `non_interactive`, which require `mypy` to download stubs; the stubs come from the wheels instead (`types-requests`). Otherwise the settings are those of CI.
* The documentation build uses Python 3.14 and Sphinx 9.2.0 rather than CI's Python 3.10 and Sphinx 5.1.1 (which Python 3.13 and later cannot run), and a stand-in for `nbsphinx`, which needs `pyzmq` (no wheel for this platform). The stand-in only registers the configuration value that `conf.py` sets, so the tutorials' `nbgallery` directive is unknown (4 errors) and 8 of the tutorials it lists are outside any toctree (8 warnings). The other 2 warnings come from building in parallel (`-j 4`), which CI does not do. A build without warnings therefore has to wait for CI.
