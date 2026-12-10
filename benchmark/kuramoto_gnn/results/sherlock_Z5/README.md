# Job Z5: validation of `892293071`

`892293071` is the final code (r10). It is one commit on `bf0110fdf`, the
code of job Z4 (see [`../sherlock_Z4/README.md`](../sherlock_Z4/README.md)),
and changes two docstrings:
* `examples/contrib/kuramoto_gnn.py`: the reload snippet of the module
  docstring now loads the checkpoint with `map_location='cpu'`, so that a
  checkpoint saved on a GPU also loads on a CPU-only machine, and calls
  `model.eval()` to disable dropout before evaluation.
* `KuramotoConv`: the note on batching says that adaptive `torchdiffeq`
  solvers choose their steps using an error norm over the entire batched
  state, so separately integrated and batched graphs may give slightly
  different results (the tolerances control the estimated local error, not
  this difference).

With docstrings removed, the abstract syntax trees of the layer and the
example equal those of `bf0110fdf`; the model file is unchanged. The commit adds no tests, so
every step runs the same test cases as job Z4. Job Z5 reran job Z4's
`validate` and `gpu` steps. Its `reload_check` step now uses the updated
[`../../reload_check.py`](../../reload_check.py), which loads the checkpoint
as the new docstring does. Three steps check the PR body
([`../../pr_body_snippets.py`](../../pr_body_snippets.py)), one more GPU step
checks a checkpoint saved on the GPU, and one more step keeps the built
documentation pages of the two classes. After `892293071` was pushed, job Z5
also ran job Z4's blog check on two revisions of the blog post (see `blog/`
below). Jobs ran on Sherlock on 2026-12-10 with the same modules,
packages and virtual environment as jobs Z2 to Z4 (Python 3.14.2, PyTorch
2.10.0, torchdiffeq 0.2.5; as before, the `versions.log` of `validate/` does
not list torchdiffeq). Job paths in the logs read `$L_SCRATCH_JOB`, `$SCRATCH`
and `$HOME`.

* `validate/` (batch job 55437582, `normal` partition, `sh04-01n29`, CPU, 4
  threads): every step's exit code as in job Z4, and the new steps pass.
  * `pytest.log`, `sparse_pytest.log`: 216 passed and 12 skipped (the
    `SparseTensor` gradient cases) without `torch_sparse`; 228 passed with
    `torch_sparse` 0.6.18. As in job Z4.
  * `mypy_compare.log`: the same 9 errors in the PR tree and in its base
    `ea2c5f62d`, none from the PR. `mypy_strict.log`,
    `sparse_mypy_strict.log`: strict `mypy` on the two modules finds no
    issues, with and without `torch_sparse`.
  * `sphinx_compare.log`: no documentation warnings that the base lacks, and
    none in the PR's files. `docs_html.log`, `docs_html_files.txt`: the built
    HTML pages that mention the two classes. We checked in them that the new
    batching sentence renders, without raw reStructuredText; the archive of
    the pages is not kept here.
  * `precommit.log`: all 14 hooks passed and changed no file. `lint_*.log`: as
    in job Z4, with the same `isort` false positive on
    `torch_geometric/contrib/nn/models/__init__.py`.
  * `example*.log`: as in job Z4. Two runs with `--seed 0` log identical
    epochs, which equal those of jobs Z to Z4 (restored model: Val 0.792,
    Test 0.779 after 5 epochs). With `--adjoint`, the first epoch logs the
    same training loss (1.9452; difference 0.0) and the restored model the
    same accuracies.
  * `example_checkpoint.log`, `reload_check.log`: the example with `--seed 0
    --epochs 20 --checkpoint`, then `reload_check.py`, which loads the file
    with `torch.load(path, map_location='cpu')` (default
    `weights_only=True`), builds `KuramotoGNN(**checkpoint['model_kwargs'])`,
    loads the `state_dict` and calls `model.eval()`, as the example's
    docstring now shows. All keys match, the model is in eval mode, and it
    reproduces the logged restored-model accuracies (Val 0.8180, Test
    0.8150).
  * `pr_body_snippets_tree.log`: the three Python blocks of the PR body, run
    in order in one process on the PR tree by `pr_body_snippets.py` (the
    dataset root and the checkpoint path are replaced by job paths). The
    layer gives a `[4, 8]` output, the model `[2708, 7]` logits on Cora, and
    the reloaded model is in eval mode: `PR BODY SNIPPETS PASSED`.
  * `pr_install.log`, `pr_body_snippets_installed.log`: the PR body's install
    command, verbatim, in a fresh virtual environment, then the same three
    blocks with the installed package. The job ran before `892293071` was
    pushed, so pip resolved the `kuramoto-gnn` branch to `bf0110fdf`, which
    differs from `892293071` only in docstrings. `PR BODY SNIPPETS PASSED`.
  * `example_oscillators_*.log`: two runs with the same output lines, as in
    job Z4 (order parameter 0.2541 at K = 0.05 and 0.9364 at K = 1; coupling
    1.5038 recovered for a true 1.5, loss 4.51e-06).
  * `benchmark_imports.log`: the 61 PyG names that the 26 scripts of this
    branch import exist in the PR tree. `duplicate_edges.log`: no graph of
    the experiments has duplicate edges.
  * `sparse_tensor_check.log`: the same 5 deliberately ill-conditioned
    comparisons miss its threshold, by 2.5e-9, 2.5e-9, 2.4e-9, 2.4e-9 and
    2.0e-6, as in job Z3b, which also ran on an `sh04` node.
    `sparse_conditioning_check.log` passes.
* `gpu/` (interactive job 55437581, `dev` partition, `sh03-17n14`, NVIDIA
  A30 MIG 1g.6gb, 4 CPUs; the node of the `gpu` steps of jobs Z to Z4):
  * `pytest_gpu.log`: 239 passed, 12 skipped (the `SparseTensor` cases;
    `torch_sparse` is not installed in this run). As in job Z4.
  * `test_counts.log`: 23 cases ran on `cuda:0` and passed, including all 9
    reduced-precision and autocast cases. Identical to job Z4's.
  * `pytest_sparse.log`: with the CPU build of `torch_sparse` and the GPU
    hidden, 228 passed, including all 12 `SparseTensor` gradient cases.
  * `example_gpu.log`, `example_cpu.log`, `example_gpu_adjoint.log`: 200
    epochs with `--seed 0`, equal to those of job Z4 (GPU: Val 0.814, Test
    0.816; CPU: Val 0.818, Test 0.815; GPU with `--adjoint`: Val 0.818, Test
    0.816).
  * `example_gpu_checkpoint.log`, `reload_gpu_on_cpu.log`: the example with
    `--seed 0 --epochs 20 --checkpoint` on the GPU (restored model: Val
    0.8080, Test 0.8120), then `reload_check.py` with the GPU hidden
    (`CUDA_VISIBLE_DEVICES=`) and a tolerance of 0.005. The checkpoint loads
    on the CPU, and the CPU evaluation gives the same accuracies (largest
    difference 0.0000).
  * `cov_report.log`: `kuramoto_conv.py` 99% (2 of 364 statements missed,
    lines 999 and 1015, the same two statements as in job Z4, where they were
    at lines 998 and 1014; 2 of 188 branches partial). `kuramoto_gnn.py`:
    100%.
  * `yaml_check.log`, `yaml_lint.log`: the CI workflow passes `check-yaml`
    and `yamllint` (both logs are empty).
* `blog/` (interactive job 55447475, `dev` partition, `sh04-18n31`, CPU, 4
  threads): job Z4's blog check (`--branch kuramoto-gnn`) on the blog post at
  `59019f01e` against `892293071`, the head of the public `kuramoto-gnn`
  branch. `59019f01e` applies a revised draft of the post: it drops three code
  blocks (the API teaser, the adjoint excerpt and the KarateClub simulator,
  which the post now links instead), rewrites the installation block (without
  the training command, and with `torchdiffeq==0.2.5`), and leaves the other
  code blocks unchanged.
  [`../../snippet_test.py`](../../snippet_test.py) therefore now treats the
  simulator block as optional (at most once); the usage block must still
  occur exactly once.
  * `snippet_test.log`: `SNIPPETS PASSED`. All 8 code blocks are checked, and
    the installation block clones `-b kuramoto-gnn` and checks out no
    revision. The 20-epoch tutorial reaches 0.816 test accuracy, as in job
    Z4.
  * `branch_head.log`: at the time of the job, the public `kuramoto-gnn`
    branch pointed to `892293071`, the commit under test.
  * `medium_blocks.log`: the 8 code blocks of the Medium version equal those
    of `index.html`.
  * `validate_py.log`, `validate_results.json`, `SOURCE_REVISION.json`: the
    blog's `validation/validate.py`. Its results equal job Z4's apart from the
    recorded revision.
  * `compat_recipe.log`: finite logits and gradients.
  * `notebook.log`, `tutorial_executed.ipynb`, `tutorial_numerics.json`:
    `NOTEBOOK PASSED`, with job Z4's outputs apart from job paths and the
    recorded revision (0.816 test accuracy after 20 epochs; logits change by
    at most 3.19e-5 when the step is halved; `edge_index` and CSR logits
    within 7.15e-7; order parameter 0.4887640178203583).
  * `blog_example.log`: the example command (200 epochs, no seed): the
    restored model reaches Val 0.816, Test 0.815.

  Before it, interactive job 55441993 (`dev`, `sh04-18n31`) ran the same check
  on the previous revision `386c2da65` against `892293071` with the original
  `snippet_test.py`; every step passed. Those logs are not kept here.
