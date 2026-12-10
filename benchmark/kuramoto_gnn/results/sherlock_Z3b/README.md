# Job Z3b: validation of `328874e26`

`328874e26` is the code of r8 (job Z4 validated the final code, `bf0110fdf`;
see [`../sherlock_Z4/README.md`](../sherlock_Z4/README.md)). It adds four
commits to `d6a2db7da`, the code of job Z3 (see
[`../sherlock_Z3/README.md`](../sherlock_Z3/README.md) for the six commits
before them):
* `13893ca31`: docstrings only (`solver_kwargs`, the self-loop term, the
  mean-field phase).
* `4d855b111`: sparse COO values are cast to the dtype of `x` before
  duplicate entries are merged, as edge weights already were; negative
  `batch` entries are checked only with squareplus attention, the only case
  that uses `batch`. The oscillator example rejects non-finite arguments.
* `3b912f91c`: under `torch.autocast`, the attention coefficients take the
  dtype of `x` after they are computed in float32.
* `328874e26`: the constructor stores a copy of `solver_kwargs`; docstrings.

The four commits add no tests; `4d855b111` and `3b912f91c` extend existing
ones, so every step runs the same test cases as job Z3. Job Z3b reran job
Z3's `validate` and `gpu` steps, and job Z2's blog check on the final blog
post. It did not run PyG's whole test suite (the commits change no PyG
module outside `torch_geometric/contrib`). Jobs ran on Sherlock on
2026-12-10 with the same modules, packages and virtual environment as jobs
Z2 and Z3 (Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5; as before, the
`versions.log` of `validate/` does not list torchdiffeq). Job paths in the
logs read `$L_SCRATCH_JOB`, `$SCRATCH` and `$HOME`.

* `validate/` (batch job 55422144, `normal` partition, `sh04-01n23`, CPU, 4
  threads): every step's exit code as in jobs Z2 and Z3.
  * `pytest.log`, `sparse_pytest.log`: 216 passed and 12 skipped (the
    `SparseTensor` gradient cases) without `torch_sparse`; 228 passed with
    `torch_sparse` 0.6.18. As in job Z3.
  * `mypy_compare.log`: the same 9 errors in the PR tree and in its base
    `ea2c5f62d`, none from the PR. `mypy_strict.log`,
    `sparse_mypy_strict.log`: strict `mypy` on the two modules finds no
    issues, with and without `torch_sparse`.
  * `sphinx_compare.log`: no documentation warnings that the base lacks, and
    none in the PR's files.
  * `precommit.log`: every hook passed and changed no file. `lint_*.log`: as
    in job Z3, with the same `isort` false positive on
    `torch_geometric/contrib/nn/models/__init__.py`.
  * `example*.log`: as in job Z3. Two runs with `--seed 0` log identical
    epochs, which equal those of jobs Z, Z2 and Z3 (restored model: Val
    0.792, Test 0.779 after 5 epochs). The `example`, `example_sparse` and
    `example_sparse_backend` runs have no seed, so their numbers vary from
    run to run. Invalid options and a missing `torch_sparse` exit with code 2.
  * `example_oscillators_*.log`: two runs with the same output lines, equal
    to those of jobs Z2 and Z3 apart from wall times (order parameter 0.2541
    at K = 0.05 and 0.9364 at K = 1; coupling 1.5038 recovered for a true
    1.5).
  * `benchmark_imports.log`: the 61 PyG names that the 26 scripts of this
    branch import exist in the PR tree. `duplicate_edges.log`: no graph of
    the experiments has duplicate edges.
  * `sparse_tensor_check.log`: the same 5 deliberately ill-conditioned
    comparisons miss its threshold, by 2.5e-9, 2.4e-9 and 2.0e-6. Job Z3 (an
    `sh02` node) gave 2.5e-9, 2.1e-9 and 2.1e-6, and job Z2 (an `sh03` node)
    2.4e-9, 2.4e-9 and 2.0e-6. These float64 comparisons use `SparseTensor`
    and CSR inputs, without autocast or `batch`. Of the code that the four
    commits change, they therefore run only the copy of `solver_kwargs` and
    `alpha.to(x.dtype)`, which leaves float64 coefficients unchanged. We did
    not run both commits on one node.
    `sparse_conditioning_check.log` passes.
* `gpu/` (interactive job 55422142, `dev` partition, `sh03-17n14`, NVIDIA
  A30 MIG 1g.6gb, 4 CPUs; the node of the `gpu` steps of jobs Z, Z2 and Z3):
  * `pytest_gpu.log`: 239 passed, 12 skipped (the `SparseTensor` cases;
    `torch_sparse` is not installed in this run). As in job Z3.
  * `test_counts.log`: 23 cases ran on `cuda:0` and passed, including all 9
    reduced-precision and autocast cases.
  * `pytest_sparse.log`: with the CPU build of `torch_sparse` and the GPU
    hidden, 228 passed, including all 12 `SparseTensor` gradient cases.
  * `test_compile_kuramoto_conv` passes in both runs.
  * `example_gpu.log`, `example_cpu.log`: 200 epochs with `--seed 0`, equal
    to those of jobs Z, Z2 and Z3 (GPU: Val 0.814, Test 0.816; CPU: Val
    0.818, Test 0.815).
  * `cov_report.log`: `kuramoto_conv.py` 99% (2 of 364 statements missed,
    lines 1041 and 1057, the same two statements as in jobs Z2 and Z3; 2 of
    188 branches partial). The partial branch of job Z3's `batch` check is
    now covered. `kuramoto_gnn.py`: 100%.
  * `yaml_check.log`, `yaml_lint.log`: the CI workflow passes `check-yaml`
    and `yamllint` (both logs are empty).
* `blog/` (interactive job 55424341, `dev` partition, `sh04-18n31`, CPU, 4
  threads): job Z2's blog check (`--branch kuramoto-gnn`) on the blog post at
  `4f2d7b797` against `328874e26`. Since `a70c86b86`, the revision that job
  Z2 checked, two code blocks have changed. The simplified excerpt of the
  integration loop drops `h=None` and gains a comment. The Kuramoto
  simulator block (block 11) and the same cell of the notebook now pass
  `add_self_loops=False`.
  * `snippet_test.log` ([`../../snippet_test.py`](../../snippet_test.py), with
    `--branch kuramoto-gnn`): `SNIPPETS PASSED`. All 11 code blocks are
    checked, and the installation block clones `-b kuramoto-gnn` and checks
    out no revision. Every number equals job Z2's:
    * the 20-epoch tutorial reaches 0.816 test accuracy;
    * halving the step changes the logits by at most 3.19e-5;
    * the `edge_index` and CSR logits differ by at most 7.15e-7;
    * the simulator's order parameter is 0.4888, with finite gradients.
  * `branch_head.log`: at the time of the job, the public `kuramoto-gnn`
    branch pointed to `328874e26`, the commit under test.
  * `medium_blocks.log`: the 11 code blocks of the Medium version equal those
    of `index.html`.
  * `validate_py.log`, `validate_results.json`, `SOURCE_REVISION.json`: the
    blog's `validation/validate.py`. Its results equal job Z2's apart from the
    recorded revision:
    * dense 5.55e-17;
    * native CSR 1.11e-16;
    * adjoint 3.88e-11;
    * RK4 4.47e-6, 2.52e-7 and 1.49e-8.
  * `compat_recipe.log`: finite logits and gradients.
  * `notebook.log`, `tutorial_executed.ipynb`, `tutorial_numerics.json`: the
    code cells of the tutorial notebook, run in order in one Python process by
    [`../../nb_run.py`](../../nb_run.py) (with `--branch kuramoto-gnn`), as in
    job Z2. `NOTEBOOK PASSED`.
    * The outputs equal job Z2's apart from job paths in warnings and the
      recorded revision.
    * The simulator cell, now with `add_self_loops=False`, prints the same
      order parameter, 0.4887640178203583.
  * `blog_example.log`: the post's example command (200 epochs, no seed): the
    restored model reaches Val 0.818, Test 0.823.
