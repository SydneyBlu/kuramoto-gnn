# Protocol: does preserving variation help, and at what cost?

**Status: v1, frozen on 2026-12-09** after the pilot (Section 8) and before
any tuning or final run. Its SHA-256 is recorded in every result. Later
changes go to the deviations log (Section 11) with a date and a reason; they
are never silent.

This study extends the reproduction of KuramotoGNN (Nguyen et al., AISTATS
2024) in PyTorch Geometric. It does not claim the method as ours. It asks one
question:

> Does preserving variation between node representations actually improve
> prediction, and at what computational cost?

## 1. Implementation version

All runs use `KuramotoConv` / `KuramotoGNN` at layer commit `8145167d1`:
branch `kuramoto-gnn` (08ad2b28d) plus the correctness fixes (per-graph
squareplus shift with an optional `batch`, edge weights only without
attention and cast to the feature dtype, checks for non-finite time and step
and for `node_dim`). Validation job 55243430 passed its tests, strict typing,
documentation build and examples. Two checks fail there exactly as on the
unfixed base commit (a float64 tolerance check for sparse inputs with
source normalization or without attention, and import sorting in a file the
fixes do not touch), and a diagnostic script that calls the internal
`edge_updater` needs the new `batch=None` argument; none of these paths is
used here (edge_index inputs, target normalization, softmax). Every result
record stores the harness commit, the layer commit, the PyTorch and PyG
versions, the device name and the protocol hash.

## 2. Hypotheses

They are hypotheses, not conclusions the write-up must reach. A supported
negative result is reported as such.

| | Question | Hypothesis | Evidence that would support it |
|---|---|---|---|
| H1 | Does Kuramoto propagation preserve distinctions between nodes? | KuramotoGNN's representations stay distinguishable over longer horizons than standard smoothing (GCN). | Relative spread `S` (Section 6.2) falls with GCN depth L = 2 → 16 but falls clearly less (or not at all) with KuramotoGNN horizon T over its range. Reported against each family's own axis and against propagation operations, never by equating T with L. |
| H2 | Does that preservation help classification? | Preserved variation improves held-out accuracy rather than merely retaining irrelevant differences. | KuramotoGNN (K = 1) beats both the zero-coupling control and GCN at matched or larger propagation, with 95% paired bootstrap CIs excluding 0, **and** the Fisher class-separation `J` moves with accuracy. Higher `S` without higher accuracy or `J` counts **against** H2. |
| H3 | Is the benefit worth the cost? | Any accuracy or stability benefit remains meaningful when runtime and memory are considered. | KuramotoGNN configurations lie on the accuracy-vs-cost Pareto front (training time per epoch, inference time, peak memory) rather than being dominated by MLP or GCN. |

## 3. Datasets

| | Cora (paper) | Actor (not in the paper) |
|---|---|---|
| Loader | `Planetoid(name='Cora')` | `torch_geometric.datasets.Actor` |
| Size | 2,708 nodes, 1,433 features, 7 classes | 7,600 nodes, 932 features, 5 classes |
| Split | public Planetoid split (140 / 500 / 1,000) | 10 fixed 60/20/20 splits (Pei et al., 2020) |
| Edge homophily (literature) | 0.81 | 0.22 |
| Run *r* = 0..9 | public split, seed *r* | split *r*, seed *r* |
| Variability | initialization only | splits **and** initialization |

Preprocessing, identical for both: row-normalized features
(`NormalizeFeatures`), self-loops removed, edges made undirected
(`to_undirected`). The edge homophily of the processed graphs is computed and
reported, not just the literature values. Actor tests transfer to a graph
whose connected nodes mostly have *different* labels, where smoothing along
edges is expected to hurt.

## 4. Models

All models have hidden width 64, ReLU, and a node-wise `Linear(64, C)`
classifier. The **representation `h`** is the classifier's input (after the
last ReLU, before the last dropout), so it means the same thing for every
model. Dropout `p` is applied to the input and to `h`.

| Model | Architecture | Propagation |
|---|---|---|
| MLP | dropout → `Linear(F, 64)` → ReLU → `h` → dropout → `Linear(64, C)` | none |
| GCN-L, L ∈ {2, 4, 8, 16} | dropout → `GCNConv(F, 64)` → ReLU → [dropout → `GCNConv(64, 64)` → ReLU] × (L−1) → `h` → dropout → `Linear(64, C)` | L sparse products |
| KuramotoGNN-T, T ∈ {4, 8, 16, 32} | `KuramotoGNN`: dropout → `Linear(F, 64)` → `KuramotoConv` (K = 1, RK4, step 1.0, 8 heads, softmax over targets, self-loops) → ReLU → `h` → dropout → `Linear(64, C)` | 4·T/step vector-field evaluations, one sparse aggregation each |
| K0-T, T ∈ {4, 8, 16, 32} | the same module with `coupling=0` | as KuramotoGNN-T (computed, multiplied by 0) |
| Step check | KuramotoGNN-T with step 0.5 for T ∈ {8, 32} | twice as many evaluations |

Notes that the write-up must carry:

- **GCN differs from the textbook GCN**, whose last convolution outputs the
  classes. Here every model shares a `Linear` head on a 64-dimensional `h`,
  and L counts message-passing layers.
- **T is not a depth.** The horizons bracket the earlier configuration (T = 8)
  and extend to where the earlier Cora sweep separated the models. Results are
  plotted per family on its own axis and against measured computation.
- **The zero-coupling control is not the MLP.** With K = 0 and Ω = X(0),
  dx/dt = X(0) integrates to X(T) = (1 + T) X(0) (RK4 is exact on constants).
  Since ReLU is positively homogeneous, K0-T computes the same *function class*
  as the MLP with `h` scaled by 1 + T. It differs in optimization: the scale
  interacts with weight decay and the effective step size, and the unused
  attention projections still exist (they get zero gradient and only weight
  decay). So MLP vs. K0 measures parameterization effects, and K0 vs.
  KuramotoGNN isolates the oscillator interaction. The K0 cost numbers are
  not the cost of an MLP, since the coupling is still computed.
- **Parameter counts** are reported (total, and the parameters that receive a
  nonzero gradient), since equal widths do not mean equal capacity.

## 5. Training and evaluation (identical for all models)

- Full-batch training with `edge_index` input for every model (no CSR, which
  backpropagates through a dense N×N gradient in PyTorch 2.10).
- Adam, cross-entropy on the training nodes, at most 1,000 epochs. Training
  stops early once the validation accuracy has not improved (strictly) for
  200 consecutive epochs. Every record stores the epoch budget, the patience
  and the number of epochs run.
- **Checkpoint rule:** the epoch with the highest validation accuracy (earliest
  on ties). Its weights are restored, and test accuracy, training accuracy and
  all representation metrics are computed from them in eval mode. The
  selected-epoch training loss is also recorded in eval mode.
- float32. `torch.use_deterministic_algorithms(True, warn_only=True)` with
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`; CUDA scatter reductions remain
  nondeterministic, and the write-up says so.
- Every run is appended to a JSON-lines file, **including failed runs** (NaN
  loss, divergence, out of memory), with a `status` field and the error.
  A resumed job retries runs without a successful record; the report keeps
  one record per run (the last successful attempt, otherwise the last
  failure) and counts the attempts.

## 6. Measurements

### 6.1 Prediction

Validation-selected test accuracy, as mean ± sample standard deviation
(ddof = 1) over the 10 runs. Comparisons are paired by run *r*: mean paired
difference, a 95% percentile bootstrap CI (10,000 resamples of the 10 pairs),
and the number of runs where each model wins. The comparisons, fixed in
advance, are:

- KuramotoGNN-T against K0-T, the MLP and each GCN-L (L = 2, 4, 8, 16), for
  every T;
- K0-T against the MLP, for every T;
- step 0.5 against step 1.0 at T = 8 and T = 32.

A pair enters a comparison only when both runs succeeded; the number of
pairs is reported with each comparison.

### 6.2 Representation

Computed on `h` of all nodes, in float64, at the selected checkpoint. Let
`E` be the set of undirected edges without self-loops (each edge once), `N`
the number of nodes and `h̄` the mean row.

- **Normalized Dirichlet energy (edge-to-random-pair ratio)**

  `R(H) = [ (1/|E|) Σ_{(i,j)∈E} ‖h_i − h_j‖² ] / [ (1/(N(N−1))) Σ_{i≠j} ‖h_i − h_j‖² ]`,

  with the denominator computed as `(2N/(N−1)) · (1/N) Σ_i ‖h_i − h̄‖²`.
  It is the graph Dirichlet energy `tr(Hᵀ L H)` per edge, divided by the mean
  squared distance between random node pairs. It is invariant to scaling and
  translation of `H`. `R < 1` means neighbours are more alike than random
  pairs, and `R ≈ 1` means no alignment with the graph. It is undefined
  (reported as NaN) when all rows are identical.
- **Relative spread (collapse)**

  `S(H) = Σ_i ‖h_i − h̄‖² / Σ_i ‖h_i‖² ∈ [0, 1]`.

  It is scale-invariant and 0 exactly when all rows are equal, so
  over-smoothing to a common vector drives it to 0. `R` cannot detect that
  collapse, because it divides it out. An all-zero `H` (every ReLU unit dead)
  counts as collapsed, `S = 0`.
- **Class separation (Fisher ratio)** on the test nodes:

  `J(H) = Σ_c n_c ‖μ_c − μ‖² / Σ_c Σ_{i∈c} ‖h_i − μ_c‖²`.

  It is scale-invariant and label-aware: it asks whether the variation that
  remains lies between classes. It is descriptive only and never used for
  selection.
- **Continuity with the earlier sweep:** the degree-normalized Dirichlet
  energy and MAD of `common.smoothness`, and the fraction of all-zero rows.

Undefined values (NaN) are never imputed: each mean reports how many finite
values it is over.

Limitations, stated in the write-up:

- High variation alone does not show useful information: `S` and `R` are
  label-blind.
- Low edgewise variation (`R < 1`) can be *desirable* within-class smoothing
  on a homophilous graph such as Cora.
- `J` measures linear, between-class scatter only.
- When `S` is near 0, `R` describes only the small variation that survived
  the collapse. That residue is typically aligned with node degree, not with
  the edges, so `R` can then exceed 1 (the pilot showed this for deep GCN).
  `R` is read together with `S`, never alone.
- All metrics describe the post-ReLU representation, at one checkpoint.

### 6.3 Computation

Measured in one dedicated job, on one GPU model, with nothing else running on
the job's GPU. Each configuration uses its final hyperparameters, seed 0, run
0's split, and the whole graph. Timings use PyTorch's default kernels, not
the deterministic ones of the training runs, which are slower by different
amounts for different operations.

- **Training time per epoch:** the median over 50 epochs (after 5 warm-up
  epochs) of forward + backward + optimizer step, with
  `torch.cuda.synchronize()`.
- **Inference time:** the median over 50 full-graph eval-mode forward passes
  under `torch.no_grad()`, after 5 warm-ups.
- **Peak memory:** `torch.cuda.max_memory_allocated()` after
  `reset_peak_memory_stats()`, separately for one training step and one
  inference pass, in MiB (2²⁰ bytes): both the increase over the memory
  allocated before the step and the total. Gradients are freed before the
  training baseline is taken, so the increase covers activations and
  gradients. The optimizer and gradients are freed before the inference
  measurement, so it covers only the model, the data and the activations.
- **Propagation operations:** sparse aggregations per forward pass (L for
  GCN; counted vector-field evaluations for KuramotoGNN). In every accuracy
  run and in the cost pass the count must equal L, or 4·⌈T/step⌉ for RK4;
  a mismatch marks the run as failed.
- The accuracy runs also record their total wall time and device name, as a
  secondary measure.

## 7. Tuning (validation data only; the same budget for every configuration)

- Grid: lr ∈ {0.01, 0.005} × weight decay ∈ {5e-4, 5e-5} × dropout p ∈
  {0.2, 0.5}, so 8 combinations.
- Each of the 13 configurations per dataset (MLP, 4 GCN, 4 KuramotoGNN, 4 K0)
  is tuned independently on 3 tuning runs: seeds 100–102, with the public
  split on Cora and splits 0–2 on Actor. That is 8 × 3 = 24 runs per
  configuration.
- Selection: the highest mean validation accuracy over the 3 tuning runs, a
  failed run counting as 0; ties go to the earlier combination in grid
  order. Tuning runs record no test-set quantity (neither test accuracy nor
  `J`). Selection refuses to run unless every configuration and grid point
  has all 3 tuning runs recorded (successful or failed).
- The step-0.5 variants reuse the hyperparameters of their step-1.0
  configuration, since they test integration error, not tuning.
- Final runs: r = 0..9 with the selected hyperparameters, so 15
  configurations × 10 runs per dataset.

## 8. Pilot (debugging and cost estimate only)

One run (r = 0) per configuration, with lr 0.01, weight decay 5e-4 and
p = 0.5, on both datasets, plus the cost pass. It checks for crashes, NaNs,
chance-level accuracy and runtime. Pilot results are stored and their
existence disclosed, but they are not evidence, and the protocol is frozen
before the tuning runs.

The pilot (jobs 55243540 and 55243543, 300 epochs, harness 55a592b13) ran
without failures. Changes made after it, before the freeze:

- **Epoch budget.** Several runs selected an epoch near the 300-epoch cap
  (e.g. GCN-4 on Cora at epoch 273, KuramotoGNN-32 on Actor at 241). The
  fixed 300 epochs became at most 1,000 with a patience of 200 (Section 5).
- **Harness fixes from an independent review** (no change of design):
  tuning selection uses only tuning records and requires all of them;
  summaries use only final records and require one hyperparameter setting
  per configuration; an all-zero `H` gets `S = 0`; the propagation check
  became a hard failure; cost-pass memory frees gradients and the optimizer
  as described in Section 6.3; the comparison list, failure handling in the
  coupling-sweep trigger and the cost figure were specified (Sections 6.1,
  9 and 10).
- **Interpretation note** on `R` near collapse (Section 6.2), prompted by
  the deep-GCN pilot runs.

Observations recorded for the write-up, not acted on: GCN with 4 or more
layers falls to chance level on Actor (selected epoch 1 to 5) with the pilot
hyperparameters; the KuramotoGNN step check (0.5 vs. 1.0) agreed to three
decimals on Cora, while on Actor at T = 32 the single runs differed by one
point of test accuracy (selected epochs 82 and 241).

## 9. Reporting

- **Figure A (prediction):** test accuracy vs. propagation, with one panel per
  dataset, GCN against L and KuramotoGNN/K0 against T on separate axes, and
  the MLP as a horizontal band (mean ± std).
- **Figure B (representation):** `S`, `R` and `J` on the same axes as Figure A.
- **Figure C (cost):** test accuracy against training time per epoch,
  inference time and total training peak memory (log x), with the Pareto
  front marked. The K0 configurations are left out, since their cost
  includes a coupling term that is computed and then multiplied by 0; the
  figure says so.
- A full table with every configuration, every metric, the parameter counts,
  the number of failed runs and the number of attempts. Failed or unstable
  configurations are shown, never dropped; means are over the successful
  runs, with the failure count.

## 10. Conditional: learnable coupling (exploratory, separate)

A diagnostic coupling sweep K ∈ {0, 0.25, 0.5, 1, 2, 4} at T = 8 runs on the
tuning runs only (validation accuracy, with the K = 1 hyperparameters). It is
outside the main comparison, which keeps K = 1 as in the earlier experiments.

- **Trigger:** the mean validation accuracy (failed runs counting as 0, as
  in tuning) spans more than 2 points across K on either dataset. Only then
  is a learnable scalar coupling investigated, on a separate branch.
- **What that variant needs:** a literature check before any novelty claim; a
  stated initialization and constraint (e.g. K = softplus(κ), initialized at
  K = 1); a test that gradients reach κ; a comparison against the
  validation-tuned fixed K, not the default; and the learned K reported per
  seed.
- **No trigger, or no consistent gain:** that is a result, and no further
  mechanism is added.

## 11. Deviations log

Every result was produced under v1 (SHA-256
`70900902da525857c318dd4070f84259bb57fe763e3423045b105879fd367782`). Entries
below change this file, and therefore its hash, after the fact; they never
change a result.

- **2026-12-09: learnable coupling (Section 10) not pursued although the
  trigger fired.** The validation span across K was 49.5 points on Cora and
  10.5 on Actor. Most of it comes from the ends of the sweep: K = 0 is the
  zero-coupling control, and K = 4 most likely exceeds the stability limit of
  RK4 with step 1 (with normalized attention, the coupling Jacobian can have
  eigenvalues of magnitude up to 2K, and RK4 is stable on the negative real
  axis only to about −2.79). Without the ends, the span is still 3.0 points
  on Cora, from K = 0.25 (78.7) to K = 1 (81.7), and 1.2 on Actor, so the
  trigger fires on Cora even without them. On Cora, accuracy is flat for
  K ∈ [0.5, 2] (81.0 to 81.7) and peaks at K = 1, the value of every main
  run. On Actor, it falls from K = 0 (37.4) to K = 1 and K = 2 (both 35.4), so
  a learned coupling could at best move toward the K = 0 control, which does
  not beat the MLP. A learned scalar would most likely settle near these grid
  values rather than improve on them, and it would need a solver step tied
  to K. Decided by the authors after seeing the K-sweep; no
  learnable-coupling run was made. (Corrected the same day: the first version
  of this entry said both spans came only from the ends of the sweep, which
  is false for Cora.)
- **2026-12-09: correction of a description (Section 3).** The 10 Actor
  splits of Pei et al. (PyG's `Actor` masks, files
  `film_split_0.6_0.2_<r>.npz`) hold 3,648 / 2,432 / 1,520 nodes, that is
  48/32/20 for training, validation and test, not 60/20/20 as Section 3
  says. The runs used these splits as planned; only the description was
  wrong.
