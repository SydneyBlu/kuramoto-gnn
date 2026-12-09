# Job W: validation of `44530c8e7`

`44530c8e7` adds three things to the PR head `0ce779764`, which job S validated as
`8145167d1`:
* `ValueError`s for an `x`, `omega` or `edge_weight` of the wrong shape (no
  broadcasting), with three tests;
* a `--seed` option of the example;
* checks of `--epochs` and `--dataset`.

Job W ran three things on Sherlock with Python 3.14.2 and PyTorch 2.10.0 on
2026-12-09: job S's validation, the torch_sparse rerun, and the code blocks
of the blog post.

* `validate/` (batch job 55311503, `normal` partition, CPU, 4 threads): job S's
  validation script on `44530c8e7`, plus four example checks.
  * `pytest.log`, `sparse_pytest.log`: `FULL_TEST=1` tests of the PR, 63 passed
    without and with `torch_sparse` 0.6.18 (60 in job S, plus the three new
    tests). Every warning comes from `torch_geometric/inspector.py:433`, a
    Python 3.14 `DeprecationWarning` of `typing._eval_type`.
  * `mypy_compare.log`: `mypy` as in `linting.yml` finds the same 9 errors in
    the PR tree and in its base `ea2c5f62d`, none from the PR.
  * `mypy_strict.log`, `sparse_mypy_strict.log`: strict `mypy` on the two
    modules finds no issues.
  * `sphinx_compare.log`: the documentation build with `-W --keep-going`
    has no warnings that the base lacks, and none in the PR's files.
  * `precommit.log`: `pre-commit run --files <PR files>` with the hooks of
    `.pre-commit-config.yaml` passed every hook and changed no file.
  * `lint_*.log`: the offline hook tools pass except `isort`. It reports
    the import order of `torch_geometric/contrib/nn/models/__init__.py`. This
    is the known false positive of jobs I to S: the `isort` hook of
    `pre-commit` skips that file.
  * `example.log`, `example_sparse.log`: the example for 5 epochs, with
    `edge_index` and with `--sparse`.
  * `example_seed_a.log`, `example_seed_b.log`, `example_seed_compare.log`:
    two runs with `--seed 0` on the CPU log identical epochs.
  * `example_bad_epochs.log`, `example_bad_dataset.log`: `--epochs 0` and
    `--dataset Foo` are rejected with exit code 2.
  * `sparse_tensor_check.log`: as in job S. The same 5 deliberately
    ill-conditioned comparisons miss the threshold, by the same amounts up
    to the last digit: one logit difference is 2.5e-9 instead of 2.4e-9.
    `EXPERIMENTS.md` discusses these comparisons.
  * `sparse_conditioning_check.log`: stopped with a `TypeError`, as in job S's
    first run. The bundle had an old copy of the script, which calls
    `edge_updater` without `batch`. `sparse/` reruns it.
* `sparse/` (batch job 55315204, `normal` partition, CPU, 4 threads): job S's
  torch_sparse rerun script on `44530c8e7`, with the check scripts of this
  branch. It shows the same 63 tests passed. `sparse_tensor_check.py` is as
  above. `sparse_conditioning_check.py` passes, with the same conclusions as
  job S's rerun: sparse inputs agree with `edge_index` to the level of
  rounding when the step is stable, and differ by about as much as a
  rounding-level perturbation of the input otherwise. The numbers differ in
  the last digits, and one perturbed-input control differs from 1e-9 to
  5e-9.
* `blog/` (job 55312220, interactive, `dev` partition, CPU, 4 threads): the
  blog post at `987415195` against `44530c8e7`.
  * `snippet_test.log`: [`../../snippet_test.py`](../../snippet_test.py)
    passes (`SNIPPETS PASSED`).
  * `blog_example.log`: the post's example command reaches 82.4% test
    accuracy after 200 epochs.
  * `blog_try1/` is the first attempt (job 55312168). Its module line lacked
    the `viz` category that `py-matplotlib` needs, so Python did not start
    (exit 127).

User-specific paths are replaced by `$HOME`, `$SCRATCH` and `$L_SCRATCH_JOB`,
and file owners by `user group`.
