# Job Z2: validation of `cc5a7d466`

`cc5a7d466` adds five commits to `25e47d72c`, the code of job Z:
* `5f1b57fe5`: `KuramotoConv.edge_update` computes the attention scores of
  float16 and bfloat16 queries and keys in float32. Without it, the scores
  can overflow before normalization. The coefficients are cast back to the
  input dtype, except under CUDA autocast. Two new tests check this:
  `test_kuramoto_conv_attention_overflow` (8 cases) and
  `test_kuramoto_conv_attention_overflow_direct_float16`.
* `ef74f1897`, `a089bce0c`: docstrings only.
* `fc6d6adb4`: the oscillator example detaches the recovered coupling before
  printing it. This removes a PyTorch `UserWarning` in job Z's logs.
* `cc5a7d466`: the CI workflow `testing_kuramoto.yml` now triggers only on
  changes to the Kuramoto modules, tests, examples and the workflow itself.
  It also runs both examples briefly on the CPU.

Float32 and float64 computations are unchanged, so job Z's results carry
over to the code paths that job Z2 does not rerun. Job Z2 reran job Z's
checks except PyG's whole test suite: the five commits change no PyG
module outside `torch_geometric/contrib`. Jobs ran on Sherlock on
2026-12-10 with the same modules and packages as job Z (Python 3.14.2,
PyTorch 2.10.0, torchdiffeq 0.2.5). As in job Z, the `versions.log` files of
`gpu/` and `blog/` record torchdiffeq 0.2.5, and that of `validate/` does not
list it. All steps use the same virtual environment. Job paths in the logs
read
`$L_SCRATCH_JOB`, `$SCRATCH` and `$HOME`.

* `validate/` (batch job 55393561, `normal` partition, `sh03-08n31`, CPU, 4
  threads): job Z's validation script, with every step's exit code as in job
  Z.
  * `pytest.log`, `sparse_pytest.log`: `FULL_TEST=1` tests of the PR.
    * 214 passed and 12 skipped without `torch_sparse`. The 12 skips are the
      `SparseTensor` gradient cases.
    * 226 passed with `torch_sparse` 0.6.18.
    * Job Z had 205 and 217; the difference is the 9 new overflow tests.
  * `mypy_compare.log`: the same 9 errors in the PR tree and in its base
    `ea2c5f62d`, none from the PR.
  * `mypy_strict.log`, `sparse_mypy_strict.log`: strict `mypy` on the two
    modules finds no issues, with and without `torch_sparse`. This includes
    the new `torch.is_autocast_enabled('cuda')` call.
  * `sphinx_compare.log`: no documentation warnings that the base lacks, and
    none in the PR's files.
  * `precommit.log`: `pre-commit run --files <PR files>` passed every hook
    and changed no file. `lint_*.log`: as in job Z, with the same `isort`
    false positive on `torch_geometric/contrib/nn/models/__init__.py`.
  * `example*.log`: as in job Z.
    * The example runs with `edge_index`, `--sparse` and `--sparse-backend
      torch_sparse`.
    * Two runs with `--seed 0` log identical epochs.
    * Invalid options and a missing `torch_sparse` exit with code 2.
  * `example_oscillators_*.log`: two runs with the same output lines.
    * The order parameter is 0.25 at K = 0.05 and 0.94 at K = 1.
    * A coupling of 1.5038 is recovered for a true 1.5.
    * The `UserWarning` about converting a tensor that requires grad, which
      job Z logged, is gone.
  * `benchmark_imports.log`: the 61 PyG names that the 26 scripts of this
    branch import exist in the PR tree.
  * `duplicate_edges.log`: no graph of the experiments has duplicate edges.
  * `sparse_tensor_check.log`: as in jobs S, W and Z, the same 5
    deliberately ill-conditioned comparisons miss its threshold, by 2e-9 to
    2e-6. Some amounts differ in the second digit from job Z's, as job Z's
    differ from job W's (see `../sherlock_Z/README.md`).
    `sparse_conditioning_check.log` passes.

* `gpu/` (interactive job 55393562, `dev` partition, `sh03-17n14`, NVIDIA
  A30 MIG 1g.6gb, 4 CPUs):
  * `pytest_gpu.log`: `FULL_TEST=1` with the GPU visible: 229 passed, 12
    skipped (the `SparseTensor` cases; `torch_sparse` is not installed in
    this run). Job Z had 220; the difference is the 9 new overflow tests.
  * `test_counts.log`: 15 cases ran on `cuda:0` and passed, including all 9
    reduced-precision and autocast cases. With attention, these cases run the
    new float32 path of `edge_update`: the reduced-precision cases with the
    cast back, the autocast cases without it. The overflow tests run on the
    CPU in both runs.
  * `pytest_sparse.log`: with the CPU build of `torch_sparse` and the GPU
    hidden, 226 passed. All 12 `SparseTensor` gradient cases pass.
  * `test_compile_kuramoto_conv` passes in both runs.
  * `example_gpu.log`, `example_cpu.log`: the example for 200 epochs with
    `--seed 0`. Both match job Z:
    * GPU: the restored best-validation model reaches Val 0.814, Test 0.816.
    * CPU: Val 0.818, Test 0.815.
  * `cov_report.log`: branch coverage of the two runs combined.
    * `kuramoto_conv.py`: 99% (2 of 347 statements missed, lines 969 and
      985; 2 of 174 branches partial). They are the same two statements as in
      job Z, which the docstring changes moved down by 16 lines.
    * `kuramoto_gnn.py`: 100%.
  * `yaml_check.log`, `yaml_lint.log`: the CI workflow passes `check-yaml` and
    `yamllint`. Both logs are empty because neither tool reports anything.
* `blog/` (batch job 55396047, `normal` partition, `sh02-10n50`, CPU, 4
  threads): the blog post at `a70c86b86` against `cc5a7d466`. The post
  installs the `kuramoto-gnn` branch of the public repository instead of a
  pinned commit. Exact revisions appear only in its validation records.
  * `snippet_test.log` ([`../../snippet_test.py`](../../snippet_test.py), with
    `--branch kuramoto-gnn`): `SNIPPETS PASSED`.
    * All 11 code blocks are checked. Job Z had 9; the post adds two:
      * a simplified excerpt of `message_and_aggregate`, the sparse path;
      * a tutorial block that runs the trained model on `edge_index` and on
        a native CSR matrix.
    * The installation block clones `-b kuramoto-gnn` and checks out no
      revision, and no code block contains a commit hash.
    * The 20-epoch tutorial reaches 0.816 test accuracy.
    * Halving the step changes the logits by at most 3.19e-5.
    * The `edge_index` and CSR logits differ by at most 7.15e-7.
    * The simulator's order parameter is 0.4888, with finite gradients.
  * `branch_head.log`: at the time of the job, the public `kuramoto-gnn`
    branch pointed to `cc5a7d466`, the commit under test. A reader who
    installs the branch then gets the code checked here.
  * `medium_blocks.log`: the 11 code blocks of the Medium version equal those
    of `index.html`.
  * `validate_py.log`, `validate_results.json`, `SOURCE_REVISION.json`: the
    blog's `validation/validate.py`, with the same errors as in job Z:
    * dense 5.55e-17;
    * native CSR 1.11e-16;
    * adjoint 3.88e-11;
    * RK4 4.47e-6, 2.52e-7 and 1.49e-8.
  * `compat_recipe.log`: finite logits and gradients.
  * `notebook.log`, `tutorial_executed.ipynb`, `tutorial_numerics.json`: the
    code cells of the tutorial notebook, run in order in one Python process
    by [`../../nb_run.py`](../../nb_run.py) (with `--branch kuramoto-gnn`).
    This is not a Jupyter kernel. `NOTEBOOK PASSED`.
    * The installation cell is not run. Both of its `git+` URLs name
      `@kuramoto-gnn`.
    * Cell 3 checks the installed package's VCS record: it asserts that the
      requested revision is `kuramoto-gnn` and prints the installed commit.
      The runner does not run those lines, since the tree is on
      `PYTHONPATH` rather than installed by pip. It checks that they compare
      with the branch name, and runs the rest of the cell.
  * `blog_example.log`: the post's example command (200 epochs, no seed): the
    restored model reaches Val 0.808, Test 0.821.
* `blog_pinned/` (batch job 55394523, `normal` partition, `sh02-08n42`):
  the same checks on the previous revision of the post, `7a0a057ba`. Its
  installation block and notebook pinned `cc5a7d466`. All steps passed with
  the same numbers as `blog/`, apart from the unseeded example (Val 0.812,
  Test 0.824). The `branch_head` step did not exist yet.
