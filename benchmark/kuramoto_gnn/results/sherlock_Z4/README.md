# Job Z4: validation of `bf0110fdf`

`bf0110fdf` is the r9 code. It adds three commits and one merge to
`328874e26`, the code of job Z3b (see
[`../sherlock_Z3b/README.md`](../sherlock_Z3b/README.md)):
* `3ef3b1091` and `bf0110fdf`: docstrings only. They reorder and condense the
  `KuramotoConv` and `KuramotoGNN` docstrings, and state that existing
  self-loops are kept and `add_self_loops=True` adds only missing ones. With
  docstrings removed, the abstract syntax trees of both modules equal those
  of `328874e26`.
* `df0682549` (merged in `305039871`): `examples/contrib/kuramoto_gnn.py`
  gains an `--adjoint` option, and its `--checkpoint` file now stores the
  constructor arguments (`model_kwargs`) next to the weights and the
  command-line arguments, so that the module docstring's three lines reload
  it.
  `examples/contrib/kuramoto_oscillators.py` reports the loss of the
  recovered coupling after training instead of the last training step's loss.
  The CI workflow `testing_kuramoto.yml` also triggers on the two `contrib`
  `__init__.py` files and smoke-runs the example with `--adjoint`.

The commits add no tests, so every step runs the same test cases as job Z3b.
Job Z4 reran job Z3b's `validate`, `gpu` and blog steps, with four more steps
for the example's new options (`example_adjoint`, `example_adjoint_compare`,
`example_checkpoint`, `reload_check`) and one more GPU run
(`example_gpu_adjoint`). It did not run PyG's whole test suite (the commits
change no PyG module outside `torch_geometric/contrib`). Jobs ran on Sherlock
on 2026-12-10 with the same modules, packages and virtual environment as jobs
Z2 to Z3b (Python 3.14.2, PyTorch 2.10.0, torchdiffeq 0.2.5; as before, the
`versions.log` of `validate/` does not list torchdiffeq). Job paths in the
logs read `$L_SCRATCH_JOB`, `$SCRATCH` and `$HOME`.

* `validate/` (batch job 55433439, `normal` partition, `sh03-08n37`, CPU, 4
  threads): every step's exit code as in job Z3b, and the new steps pass.
  * `pytest.log`, `sparse_pytest.log`: 216 passed and 12 skipped (the
    `SparseTensor` gradient cases) without `torch_sparse`; 228 passed with
    `torch_sparse` 0.6.18. As in job Z3b.
  * `mypy_compare.log`: the same 9 errors in the PR tree and in its base
    `ea2c5f62d`, none from the PR. `mypy_strict.log`,
    `sparse_mypy_strict.log`: strict `mypy` on the two modules finds no
    issues, with and without `torch_sparse`.
  * `sphinx_compare.log`: no documentation warnings that the base lacks, and
    none in the PR's files.
  * `precommit.log`: every hook passed and changed no file, including
    `check-yaml` and `yamllint` on the CI workflow. `lint_*.log`: as in job
    Z3b, with the same `isort` false positive on
    `torch_geometric/contrib/nn/models/__init__.py`.
  * `example*.log`: as in job Z3b. Two runs with `--seed 0` log identical
    epochs, which equal those of jobs Z to Z3b (restored model: Val 0.792,
    Test 0.779 after 5 epochs). The `example`, `example_sparse` and
    `example_sparse_backend` runs have no seed, so their numbers vary from
    run to run. Invalid options and a missing `torch_sparse` exit with code 2.
  * `example_adjoint.log`, `example_adjoint_compare.log`: the example with
    `--seed 0 --adjoint` (5 epochs). Its first epoch logs the same training
    loss as the seeded run without `--adjoint` (1.9452; difference 0.0), as
    expected, since both integrate the same forward pass on the same RK4 grid.
    The restored model reaches Val 0.792, Test 0.779.
  * `example_checkpoint.log`, `reload_check.log`: the example with `--seed 0
    --epochs 20 --checkpoint`, then
    [`../../reload_check.py`](../../reload_check.py) as of `8f0fd04fc` (job
    Z5 updated it for the r10 docstring), which loads the file
    with `torch.load`'s default arguments (`weights_only=True`), builds
    `KuramotoGNN(**checkpoint['model_kwargs'])` and loads the `state_dict`,
    as the example's docstring shows. All keys match, and the reloaded model
    reproduces the logged restored-model accuracies (Val 0.8180, Test 0.8150).
  * `example_oscillators_*.log`: two runs with the same output lines (order
    parameter 0.2541 at K = 0.05 and 0.9364 at K = 1; coupling 1.5038
    recovered for a true 1.5, as in jobs Z2 to Z3b). The reported loss is now
    that of the recovered coupling, 4.51e-06.
  * `benchmark_imports.log`: the 61 PyG names that the 26 scripts of this
    branch import exist in the PR tree. `duplicate_edges.log`: no graph of
    the experiments has duplicate edges.
  * `sparse_tensor_check.log`: the same 5 deliberately ill-conditioned
    comparisons miss its threshold, by 2.4e-9, 2.4e-9 and 2.0e-6 (job Z3b, an
    `sh04` node: 2.5e-9, 2.4e-9 and 2.0e-6). The layer code is unchanged apart
    from docstrings, so the difference is rounding between runs.
    `sparse_conditioning_check.log` passes.
* `gpu/` (interactive job 55433438, `dev` partition, `sh03-17n14`, NVIDIA
  A30 MIG 1g.6gb, 4 CPUs; the node of the `gpu` steps of jobs Z to Z3b):
  * `pytest_gpu.log`: 239 passed, 12 skipped (the `SparseTensor` cases;
    `torch_sparse` is not installed in this run). As in job Z3b.
  * `test_counts.log`: 23 cases ran on `cuda:0` and passed, including all 9
    reduced-precision and autocast cases.
  * `pytest_sparse.log`: with the CPU build of `torch_sparse` and the GPU
    hidden, 228 passed, including all 12 `SparseTensor` gradient cases.
  * `example_gpu.log`, `example_cpu.log`: 200 epochs with `--seed 0`, equal
    to those of jobs Z to Z3b (GPU: Val 0.814, Test 0.816; CPU: Val 0.818,
    Test 0.815). `example_gpu_adjoint.log`: the same on the GPU with
    `--adjoint`, Val 0.818, Test 0.816.
  * `cov_report.log`: `kuramoto_conv.py` 99% (2 of 364 statements missed,
    lines 998 and 1014, the same two statements as in job Z3b, where the
    longer docstrings put them at lines 1041 and 1057; 2 of 188 branches
    partial). `kuramoto_gnn.py`: 100%.
  * `yaml_check.log`, `yaml_lint.log`: the CI workflow passes `check-yaml`
    and `yamllint` (both logs are empty).
* `blog/` (interactive job 55436304, `dev` partition, `sh04-18n32`, CPU, 4
  threads): job Z3b's blog check (`--branch kuramoto-gnn`) on the blog post
  at `f743ee69a` against `bf0110fdf`, run after `bf0110fdf` was pushed to the
  public `kuramoto-gnn` branch. Since `4f2d7b797`, the revision that job Z3b
  checked, an editorial revision has changed five code blocks: it adds a
  simplified excerpt of `forward` (block 2), replaces the excerpt of the
  integration loop by one of the attention call and `_integrate` (block 5),
  shortens the tutorial's training block (block 9), drops the block that
  halved the step size (the notebook keeps it), and leaves the comparison of
  `edge_index` and CSR logits to the notebook (block 10 only builds the CSR
  input and runs the model).
  * `snippet_test.log` ([`../../snippet_test.py`](../../snippet_test.py), with
    `--branch kuramoto-gnn`): `SNIPPETS PASSED`. All 11 code blocks are
    checked, and the installation block clones `-b kuramoto-gnn` and checks
    out no revision. The 20-epoch tutorial reaches 0.816 test accuracy, and
    the simulator's order parameter is 0.4888, with finite gradients, as in
    job Z3b.
  * `branch_head.log`: at the time of the job, the public `kuramoto-gnn`
    branch pointed to `bf0110fdf`, the commit under test.
  * `medium_blocks.log`: the 11 code blocks of the Medium version equal those
    of `index.html`.
  * `validate_py.log`, `validate_results.json`, `SOURCE_REVISION.json`: the
    blog's `validation/validate.py`. Its results equal job Z3b's apart from the
    recorded revision (dense 5.55e-17; native CSR 1.11e-16; adjoint 3.88e-11;
    RK4 4.47e-6, 2.52e-7 and 1.49e-8).
  * `compat_recipe.log`: finite logits and gradients.
  * `notebook.log`, `tutorial_executed.ipynb`, `tutorial_numerics.json`: the
    code cells of the tutorial notebook, run in order in one Python process by
    [`../../nb_run.py`](../../nb_run.py) (with `--branch kuramoto-gnn`).
    `NOTEBOOK PASSED`, with the outputs of job Z3b apart from job paths in
    warnings and the recorded revision: 0.816 test accuracy after 20 epochs,
    logits that change by at most 3.19e-5 when the step is halved, `edge_index`
    and CSR logits within 7.15e-7, and order parameter 0.4887640178203583.
  * `blog_example.log`: the post's example command (200 epochs, no seed): the
    restored model reaches Val 0.814, Test 0.823.

Before the push, interactive job 55433436 (`dev`, `sh04-18n31`) ran the same
blog check on `f743ee69a` against `328874e26`, then the public branch head
(every step passed), and against `bf0110fdf` (every step but `branch_head`
passed, since the branch still pointed to `328874e26`). Those logs are not
kept here; their notebook and `validate.py` results equal the ones above.
