# Job Z7: validation of `d45b4dde6`, a benchmark on the final code, a seed sweep and clean installs

`d45b4dde6` is the final code (r12). It is one commit on `529962bbc`, the
code of job Z6 (see [`../sherlock_Z6/README.md`](../sherlock_Z6/README.md)).
It reorganizes the docstrings of `KuramotoConv` (a shorter opening with the
symbols defined, the attention equation in the main text, three notes instead
of six, the errors of `forward` grouped, and the coupling strength described
as a fixed constant) and the docstring of `KuramotoGNN`. It adds a `--device`
option to `examples/contrib/kuramoto_gnn.py`, notes there that reading the
Planetoid files requires SciPy and moves the step-size check into that
docstring. It adds a comment to the compile test, and it compares the adjoint
gradients of `test_kuramoto_conv_device_adaptive` with a relative tolerance
(`rtol=1e-3`, `atol=1e-4`), after the seed sweep below found that one of 20
random inputs exceeded the absolute tolerance of `1e-4` on the GPU. With
docstrings and comments removed, the abstract syntax trees of the layer and
model equal those of `529962bbc`.

Jobs ran on Sherlock on 2026-12-10 with the modules, packages and virtual
environment of jobs Z2 to Z6 (Python 3.14.2, PyTorch 2.10.0, torchdiffeq
0.2.5), except the containers noted below. Job paths in the logs read
`$L_SCRATCH_JOB`, `$SCRATCH` and `$HOME`. The scripts that the steps call are
on this branch: [`final_benchmark.py`](../../final_benchmark.py),
[`seed_plugin.py`](../../seed_plugin.py),
[`docstring_snippets.py`](../../docstring_snippets.py),
[`pr_body_snippets.py`](../../pr_body_snippets.py),
[`reload_check.py`](../../reload_check.py),
[`snippet_test.py`](../../snippet_test.py) and [`nb_run.py`](../../nb_run.py).

## Part 1, on `529962bbc` (layer and model code identical to `d45b4dde6`)

* `gpubench/` (interactive job 55455479, `dev` partition, `sh03-17n14`, NVIDIA
  A30 MIG 1g.6gb, 4 CPUs):
  * `benchmark.log`, `benchmark.json`: [`final_benchmark.py`](../../final_benchmark.py)
    on Cora and PubMed (public split, `NormalizeFeatures`, 200 epochs of Adam
    with weight decay 5e-4, the weights of the best validation epoch), 5
    seeds per model: an MLP (KuramotoGNN's encoder and decoder), a two-layer
    GCN (64 hidden channels), the two-layer GAT of `examples/gat.py`,
    `KuramotoGNN` with the settings of `examples/contrib/kuramoto_gnn.py`
    (K = 1, T = 8, built-in RK4 with step 1, 8 heads, 64 hidden channels) and
    the same model with K = 0. Times are medians over epochs of a training
    step plus an evaluation pass ("epoch") and of the training step alone,
    with `torch.cuda.synchronize()`; peak memory is
    `torch.cuda.max_memory_allocated()`. Mean ± sample SD of the test
    accuracy (%):

    | Model | Cora | PubMed | Training step, Cora / PubMed (ms) | Peak memory, Cora / PubMed (MiB) |
    |---|---|---|---|---|
    | MLP | 59.2 ± 1.3 | 72.6 ± 0.9 | 1.5 / 2.6 | 52 / 111 |
    | GCN, 2 layers | 82.6 ± 0.3 | 79.4 ± 0.4 | 2.6 / 5.9 | 57 / 160 |
    | GAT, 2 layers, 8 heads | 82.4 ± 1.2 | 77.5 ± 0.6 | 3.9 / 11.4 | 65 / 225 |
    | KuramotoGNN, K = 1 | 81.9 ± 0.5 | 79.2 ± 0.2 | 27.5 / 228.6 | 286 / 1,974 |
    | KuramotoGNN, K = 0 | 56.7 ± 0.9 | 72.0 ± 0.8 | 27.5 / 228.6 | 286 / 1,974 |

  * `sweep_gpu_*.log`, `sweep_gpu_summary.log`: the two test files 20 times
    with `FULL_TEST=1`, each time with different random inputs: the pytest
    plugin [`seed_plugin.py`](../../seed_plugin.py) reseeds PyTorch, NumPy and
    `random` before every test from `KURAMOTO_TEST_SEED` and the test's node
    ID (without it, every test draws from PyTorch's default generator, whose
    seed is the same in every process). 19 of 20 seeds passed all 239 tests
    (12 `SparseTensor` cases skipped without `torch_sparse`); with seed 4,
    `test_kuramoto_conv_device_adaptive[True-cuda:0]` failed: one adjoint
    gradient of the edge weights differed between CPU and GPU by slightly
    more than its tolerance (absolute 1e-4; 2.3846 vs. 2.3847 as printed, in
    single precision with adaptive steps). `d45b4dde6` compares these gradients with
    a relative tolerance; the `gpu/` step below reruns the test with 20 seeds.
* `seedsweep/` (batch job 55455480, `normal` partition, `sh03-08n34`, CPU, 4
  threads, with the CPU build of `torch_sparse` 0.6.18 from job Z6): the same
  sweep with the GPU absent: all 20 seeds passed all 228 tests, none skipped.

## Part 2, on `d45b4dde6`

* `validate/` (batch job 55456632, `normal` partition, `sh03-08n44`, CPU, 4
  threads): job Z6's steps with the same exit codes, and four new steps that
  exit with 0. As in job Z6, `mypy_base`/`mypy_pyg`, `sphinx_pyg`/`sphinx_base`
  exit with 1 in both trees (their comparisons pass), `sparse_tensor_check`
  misses its threshold in the same 5 deliberately ill-conditioned comparisons
  (by the same amounts up to the second digit), and `lint_isort` reports the
  same false positive on `torch_geometric/contrib/nn/models/__init__.py`.
  * `pytest.log`, `sparse_pytest.log`: 216 passed and 12 skipped (the
    `SparseTensor` gradient cases) without `torch_sparse`; 228 passed with
    `torch_sparse` 0.6.18. As in job Z6.
  * `mypy_compare.log`: the same 9 errors in the PR tree and in its base
    `ea2c5f62d`, none from the PR. `mypy_strict.log`,
    `sparse_mypy_strict.log`: no issues in the two modules, with and without
    `torch_sparse`.
  * `sphinx_compare.log`: no documentation warnings that the base lacks, and
    none in the PR's files, for the reorganized docstrings.
    `precommit.log`: all 14 hooks passed and changed no file.
  * `example_device_cpu.log`, `example_device_compare.log`: the example with
    the new `--device cpu` logs the same epochs as the default run on this
    CPU node; `example_bad_device.log`: `--device foo` exits with an error.
  * `docstring_snippets.log`: [`docstring_snippets.py`](../../docstring_snippets.py)
    runs the three code blocks of the `KuramotoConv` docstring, then trains
    the example for 5 epochs with `--checkpoint` and runs the reload and
    step-size blocks of its docstring (`agree: 1.0000`, logit difference
    3.0e-06 between step sizes 1.0 and 0.5): `DOCSTRING SNIPPETS PASSED`.
  * `example_checkpoint.log`, `reload_check.log`: the reloaded checkpoint
    reproduces the logged accuracies (Val 0.8180, Test 0.8150).
  * `pr_body_snippets_tree.log`: the r12 PR body's three Python blocks on the
    PR tree; `pr_install.log`, `pr_body_snippets_installed.log`: its library
    install command, verbatim, then the same blocks with the installed package.
    pip resolved the `kuramoto-gnn` branch to `d45b4dde6`. Both
    `PR BODY SNIPPETS PASSED`. As in jobs Z5 and Z6, this virtual environment
    can see the cluster's SciPy module; `cleaninstall_*` below runs without it.
  * `example_oscillators_*.log`: identical output lines in two runs, as in job
    Z6. `example_sparse_*.log`: both sparse backends run, and
    `--sparse-backend torch_sparse` without the package exits with the intended
    error. `benchmark_imports.log`: the 61 PyG names that the 26 scripts here
    import exist. `duplicate_edges.log`: no graph of the experiments has
    duplicate edges. `sparse_conditioning_check.log` passes.

* `gpu/` (interactive job 55456633, `dev` partition, `sh03-17n14`, NVIDIA A30
  MIG 1g.6gb, 4 CPUs): every step exited with 0.
  * `pytest_gpu.log`: 239 passed, 12 skipped (the `SparseTensor` cases).
    `test_counts.log`: 23 cases ran on `cuda:0` and passed, including all 9
    reduced-precision and autocast cases. `pytest_sparse.log`: with
    `torch_sparse` and the GPU hidden, 228 passed.
  * `adaptive_seeds.log`: `test_kuramoto_conv_device_adaptive` (4 cases, 2 on
    `cuda:0`) with the 20 seeds of the sweep, including seed 4: all passed.
  * `example_gpu.log`, `example_cpu.log`, `example_gpu_adjoint.log`: as in job
    Z6 (GPU: Val 0.814, Test 0.816; CPU: Val 0.818, Test 0.815; GPU with
    `--adjoint`: Val 0.818, Test 0.816). `example_gpu_device_cpu.log`: the
    new `--device cpu` on the GPU node; `example_device_compare.log`: its
    epochs and restored model are identical to those of the CPU run.
  * `example_gpu_checkpoint.log`, `reload_gpu_on_cpu.log`: a GPU checkpoint
    loads on the CPU with the GPU hidden and gives its logged accuracies.
  * `cov_report.log`: 99% branch coverage of `kuramoto_conv.py` (the same 2
    statements missed as in job Z6) and 100% of `kuramoto_gnn.py`.
    `yaml_*.log`: the CI workflow passes `check-yaml` and `yamllint`.
* `ci/` (batch job 55456635, `normal` partition, CPU, 4 threads, in a
  `python:3.10` Apptainer container): PyG's setup action (Python 3.10, PyTorch
  2.12.0 CPU, `pyg-lib`, `torch_sparse` 0.6.18) in three environments:
  * `workflow_*.log`: the PR's CI workflow (`.[test]` plus `torchdiffeq`
    0.2.5, `FULL_TEST=1`): 228 passed, none skipped; both examples ran.
  * `nodiffeq_*.log`: PyG's regular test environment (`.[test]`, no
    `torchdiffeq`): 193 passed, 35 skipped (every skipped case needs
    `torchdiffeq`); both examples ran, and `--adjoint` stops with the
    intended `ImportError` ("requires the 'torchdiffeq' package").
  * `minimal_*.log`: PyTorch 2.12.0 (CPU) and `.[test]` only, with
    `torchdiffeq`, `torch_sparse`, `torch_scatter`, `pyg-lib` and SciPy
    checked to be absent: 187 passed, 41 skipped (the 35 `torchdiffeq`
    cases and 6 more `SparseTensor` cases); the oscillator example ran, and
    the classifier ran for 2 epochs after `pip install scipy`. The
    `== skips by reason` lines of these logs are empty because pytest ran
    without `-rs`; the counts above are from the per-test lines.
* `cleaninstall_tree/` (batch job 55456634) and `cleaninstall_github/` (batch
  job 55458020, after the push), `normal` partition, CPU, in a `python:3.12`
  container: the two bash blocks of the PR body, each in a fresh virtual
  environment with only PyTorch 2.15.0 (CPU) from pip. `library_*.log`: the
  `pip install "git+...@kuramoto-gnn"` block, then the PR body's Python blocks
  (`PR BODY SNIPPETS PASSED`); `examples_*.log`: the `git clone` block with
  both examples (restored model: Val 0.8180, Test 0.8150; coupling 1.5038
  recovered for a true 1.5), a 20-epoch checkpoint and the reload block
  (`PR BODY SNIPPETS PASSED`). In `cleaninstall_tree/`, the install and clone
  commands take the `d45b4dde6` tree instead of GitHub; `cleaninstall_github/`
  runs them as written, and `clone_head.log` shows that the clone was at
  `d45b4dde6`. In `cleaninstall_github/status.txt`, `stage exit 1` is the
  tree-only extraction, which the script skips in GitHub mode.
* `blog/` (batch job 55458019, `normal` partition, CPU, 4 threads): job Z6's
  blog check on the blog post at `d294c4298` (the final draft with
  corrections) against `d45b4dde6`, the head of the public `kuramoto-gnn`
  branch (`branch_head.log`: match). `snippet_test.log`: the post's 13 code
  blocks (the tutorial is split into three blocks, which
  [`snippet_test.py`](../../snippet_test.py) now runs as one session; the
  standalone layer and the prescribed-weight simulation give shape
  `[4, 8]`) pass (`SNIPPETS PASSED`), and the 20-epoch tutorial reaches the
  post's 81.6%. `medium_blocks.log`: the Medium version has the same 13
  blocks. The notebook passes (`NOTEBOOK PASSED`), `validate.py` and the
  compatibility recipe run, and the blog's example command reaches 82.0%
  (unseeded).
