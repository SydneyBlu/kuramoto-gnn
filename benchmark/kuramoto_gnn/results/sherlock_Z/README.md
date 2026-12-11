# Job Z: final validation of `25e47d72c`

`25e47d72c` was the final PR candidate after the review rounds that followed
job W. The commit messages of `44530c8e7..25e47d72c` describe its changes.
On top of `44530c8e7`, job W's code, it adds:
* merging of duplicate edges;
* checks of the coupling and solver options, of edge indices (bounds and
  dtype), of `batch` and of `omega`;
* `return_attention_weights` in `KuramotoConv.forward`;
* squareplus in reduced precision, with mixed-precision and batching tests;
* the example's best-validation restore and its `--sparse-backend` option;
* the CI workflow `testing_kuramoto.yml`;
* the oscillator example `examples/contrib/kuramoto_oscillators.py`;
* docstring corrections.

Job Z ran four steps on Sherlock on 2026-12-09, with Python 3.14.2, PyTorch
2.10.0 (module `py-pytorch/2.10.0_py314`) and torchdiffeq 0.2.5. All four
steps use the same virtual environment. The `versions.log` files of `gpu/`
and `blog/` and `fullsuite/pip_list.log` record torchdiffeq 0.2.5; the
`versions.log` of `validate/` does not list it. Job paths
in the logs read `$L_SCRATCH_JOB`, `$SCRATCH` and `$HOME`.

* `validate/` (batch job 55364086, `normal` partition, `sh02-01n17`, CPU, 4
  threads): job W's validation script, plus four new checks: the oscillator
  example, the `--sparse-backend` option, the PyG imports of the scripts of
  this branch, and duplicate edges.
  * `pytest.log`, `sparse_pytest.log`: `FULL_TEST=1` tests of the PR.
    * 205 passed and 12 skipped without `torch_sparse`. The 12 skips are the
      `SparseTensor` gradient cases.
    * 217 passed with `torch_sparse` 0.6.18.
  * `mypy_compare.log`: `mypy` as in `linting.yml` finds the same 9 errors in
    the PR tree and in its base `ea2c5f62d`, none from the PR.
  * `mypy_strict.log`, `sparse_mypy_strict.log`: strict `mypy` on the two
    modules finds no issues.
  * `sphinx_compare.log`: the documentation build with `-W --keep-going` has
    no warnings that the base lacks, and none in the PR's files.
  * `precommit.log`: `pre-commit run --files <PR files>` passed every hook
    and changed no file.
  * `lint_*.log`: the offline hook tools pass except `isort`. It reports the
    known false positive on `torch_geometric/contrib/nn/models/__init__.py`
    (see job I in `EXPERIMENTS.md`).
  * `example*.log`: the example for 5 epochs, with `edge_index`, with
    `--sparse` (native PyTorch CSR) and with `--sparse-backend torch_sparse`.
    * Two runs with `--seed 0` log identical epochs.
    * `--epochs 0` and `--dataset Foo` exit with code 2.
    * `--sparse --sparse-backend torch_sparse` exits with code 2, and so does
      `--sparse-backend torch_sparse` without `torch_sparse` installed.
  * `example_oscillators_*.log`: `kuramoto_oscillators.py` twice, with the
    same output lines apart from wall time.
    * The order parameter is 0.25 at K = 0.05 and 0.94 at K = 1.
    * The inverse problem recovers a coupling of 1.5038 for a true 1.5.
  * `benchmark_imports.log`
    ([`../../benchmark_imports_check.py`](../../benchmark_imports_check.py)):
    every PyG name that the 26 scripts of this branch import (61 names)
    exists in the PR tree.
  * `duplicate_edges.log`
    ([`../../duplicate_edge_check.py`](../../duplicate_edge_check.py)): the
    graphs of every experiment, loaded as the scripts load them, have no
    duplicate (source, target) pairs. The merging itself therefore changes
    no result of this branch. The same commit, `f2f65d0f9`, also sorts edge
    lists that are not sorted by source node, which can change results by
    rounding; "Code version." in
    [`../../EXPERIMENTS.md`](../../EXPERIMENTS.md) lists the runs it affects.
  * `sparse_tensor_check.log`: as in jobs S and W, the same 5 deliberately
    ill-conditioned comparisons miss its threshold, by 2e-9 to 2e-6.
    * Some amounts differ from job W's in the second digit (for example
      2.1e-9 against 2.4e-9). The script is seeded, and the float64 code
      path is the same.
    * The variation between runs on different nodes fits the conditioning
      analysis in `EXPERIMENTS.md`: RK4 with step 1 amplifies rounding
      differences in the last digits in these cases.
    * `sparse_conditioning_check.log` passes.
* `gpu/` (interactive job 55364377, `dev` partition, `sh03-17n14`, NVIDIA
  A30 MIG 1g.6gb, 4 CPUs):
  * `pytest_gpu.log`: `FULL_TEST=1` with the GPU visible: 220 passed, 12
    skipped (the `SparseTensor` cases; `torch_sparse` is not installed in
    this run).
  * `test_counts.log`: 15 cases ran on `cuda:0` and passed, including all 9
    reduced-precision and autocast cases.
  * `pytest_sparse.log`: with the CPU build of `torch_sparse` and the GPU
    hidden, 217 passed. All 12 `SparseTensor` gradient cases pass, including
    the adjoint ones.
  * `example_gpu.log`, `example_cpu.log`: the example for 200 epochs with
    `--seed 0`.
    * GPU: the restored best-validation model reaches Val 0.814, Test 0.816.
    * CPU: Val 0.818, Test 0.815.
  * `cov_report.log`: branch coverage of the GPU run and the `torch_sparse`
    run combined.
    * `kuramoto_conv.py`: 99% (2 of 340 statements missed, lines 953 and
      969; 2 of 172 branches partial).
    * `kuramoto_gnn.py`: 100%.
    * The report also lists the rest of PyG. Only the two Kuramoto rows are
      meaningful.
  * `yaml_check.log`, `yaml_lint.log`: the CI workflow passes `check-yaml` and
    `yamllint` with the repository's settings.
* `blog/` (batch job 55364378, `normal` partition, `sh04-01n25`, CPU, 4
  threads): the blog post at `d569a28fb` against `25e47d72c`.
  * `snippet_test.log` ([`../../snippet_test.py`](../../snippet_test.py)):
    `SNIPPETS PASSED`.
    * All 9 code blocks are checked.
    * The installation block pins `25e47d72c`.
    * The runnable blocks give the stated shapes.
    * The 20-epoch tutorial reaches 0.816 test accuracy.
    * Halving the step changes the logits by at most 3.19e-5.
    * The simulator's order parameter is 0.4888, with finite gradients.
    * The simplified excerpts use parameter names of the real methods, in
      order.
  * `medium_blocks.log`: the code blocks of the Medium version equal those
    of `index.html`.
  * `validate_py.log`, `validate_results.json`, `SOURCE_REVISION.json`: the
    blog's `validation/validate.py` (Table 1), CPU float64.
    * dense 5.55e-17;
    * native CSR 1.11e-16;
    * adjoint 3.88e-11;
    * RK4 errors 4.47e-6, 2.52e-7 and 1.49e-8 at steps 0.2, 0.1 and 0.05.
    * Every assertion holds.
  * `compat_recipe.log`: `compatibility_recipe.py` gives finite logits and
    gradients.
  * `notebook.log`, `tutorial_executed.ipynb`, `tutorial_numerics.json`: the
    code cells of the tutorial notebook, run in order in one Python process
    by [`../../nb_run.py`](../../nb_run.py). This is not a Jupyter kernel.
    The installation cell is not run; its pin `25e47d72c` is checked.
    `NOTEBOOK PASSED`.
  * `blog_example.log`: the post's example command (200 epochs, no seed): the
    restored model reaches Val 0.808, Test 0.818.
* `fullsuite/` (batch job 55364376, `normal` partition, `sh02-10n60`, 8 CPUs):
  PyG's whole test suite as the PR's CI selects it (`pytest test/ -m "not rag
  and not dataset"`, without `FULL_TEST`). It ran on the PR tree and on its
  base `ea2c5f62d` side by side, with 4 threads each.
  * Both runs reached the 135-minute limit at the same place,
    `test/nn/models/test_basic_gnn.py::test_gat[lstm-...]`, whose cases were
    slow on this node. pytest therefore wrote no JUnit XML, and `compare.log`
    only reports the missing file.
  * `partial_compare.py`, `partial_compare.log` compare the outcomes in the
    verbose logs instead.
    * 5,132 tests have an outcome on both trees: everything before that
      point, including `test/contrib`, `test/data`, `test/loader` and
      `test/nn/conv`.
    * **No regressions.**
    * 3 tests fail on both trees alike (`test_feature_store`,
      `test_dataloader_on_disk_dataset[2]`, `test_gnn_cheatsheet`). Their
      tracebacks come at the end of a pytest session, which the limit cut
      off.
    * The PR's 217 Kuramoto tests ran inside the suite: 204 passed and 13
      skipped.
  * The rest of the suite did not run on either tree. The PR changes no PyG
    module outside `torch_geometric/contrib`.
