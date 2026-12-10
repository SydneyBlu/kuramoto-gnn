# Job Z6: validation of `529962bbc`

`529962bbc` is the final code (r11). It is one commit on `892293071`, the
code of job Z5 (see [`../sherlock_Z5/README.md`](../sherlock_Z5/README.md)),
and changes only documentation: the docstrings and comments of
`KuramotoConv` and `KuramotoGNN` (a shorter, reorganized class docstring
with a guide to the main arguments and solver settings; the sparse layout
`adj_t[i, j]`, the built-in step count, the mean-field phase sum and the
private `torchdiffeq` solver table stated precisely), the descriptions of the
two examples in `examples/contrib/README.md`, and the docstrings of the two
examples, which now record their outputs.

With docstrings and comments removed, the abstract syntax trees of all four
changed Python files equal those of `892293071`. The commit adds no tests, so
every step runs the same test cases as job Z5. Job Z6 reran job Z5's
`validate` and `gpu` steps unchanged, with the PR body steps on the r11 body
(whose Python blocks and install command are those of the r10 body). A new
step, `ciupstream`, runs the PR's CI workflow in the environment of PyG's
setup action (see below). After `529962bbc` was pushed, job Z5's blog check
ran against it (see `blog/`). Jobs ran on Sherlock on 2026-12-10 with the same
modules, packages and virtual environment as jobs Z2 to Z5 (Python 3.14.2,
PyTorch 2.10.0, torchdiffeq 0.2.5; as before, the `versions.log` of
`validate/` does not list torchdiffeq). Job paths in the logs read
`$L_SCRATCH_JOB`, `$SCRATCH` and `$HOME`.

* `validate/` (batch job 55447818, `normal` partition, `sh04-13n29`, CPU, 4
  threads): every step's exit code as in job Z5.
  * `pytest.log`, `sparse_pytest.log`: 216 passed and 12 skipped (the
    `SparseTensor` gradient cases) without `torch_sparse`; 228 passed with
    `torch_sparse` 0.6.18. As in job Z5.
  * `mypy_compare.log`: the same 9 errors in the PR tree and in its base
    `ea2c5f62d`, none from the PR. `mypy_strict.log`,
    `sparse_mypy_strict.log`: strict `mypy` on the two modules finds no
    issues, with and without `torch_sparse`.
  * `sphinx_compare.log`: no documentation warnings that the base lacks, and
    none in the PR's files. `docs_html.log`, `docs_html_files.txt`: the built
    HTML pages that mention the two classes. We checked in them that the
    rewritten docstrings render, with their notes and equations and without
    raw reStructuredText; the archive of the pages is not kept here.
  * `precommit.log`: all 14 hooks passed and changed no file. `lint_*.log`: as
    in job Z5, with the same `isort` false positive on
    `torch_geometric/contrib/nn/models/__init__.py`.
  * `example*.log`: as in job Z5. Two runs with `--seed 0` log identical
    epochs (restored model: Val 0.792, Test 0.779 after 5 epochs). With
    `--adjoint`, the first epoch logs the same training loss (1.9452;
    difference 0.0).
  * `example_checkpoint.log`, `reload_check.log`: the example with `--seed 0
    --epochs 20 --checkpoint`, then `reload_check.py`: all keys match, the
    model is in eval mode, and it reproduces the logged restored-model
    accuracies (Val 0.8180, Test 0.8150).
  * `pr_body_snippets_tree.log`: the three Python blocks of the r11 PR body,
    run in order in one process on the PR tree by `pr_body_snippets.py`:
    `PR BODY SNIPPETS PASSED`.
  * `pr_install.log`, `pr_body_snippets_installed.log`: the PR body's install
    command, verbatim, in a fresh virtual environment, then the same three
    blocks with the installed package. The job ran before `529962bbc` was
    pushed, so pip resolved the `kuramoto-gnn` branch to `892293071`, which
    differs from `529962bbc` only in documentation. `PR BODY SNIPPETS PASSED`.
  * `example_oscillators_*.log`: two runs with the same output lines, as in
    job Z5 (order parameter 0.1661 initially, 0.2541 at K = 0.05 and 0.9364
    at K = 1; coupling 1.5038 recovered for a true 1.5, loss 4.51e-06). These
    are the outputs that the example's docstring now records.
  * `benchmark_imports.log`: the 61 PyG names that the 26 scripts of this
    branch import exist in the PR tree. `duplicate_edges.log`: no graph of
    the experiments has duplicate edges.
  * `sparse_tensor_check.log`: the same 5 deliberately ill-conditioned
    comparisons as in job Z5 miss its threshold, by the same amounts.
    `sparse_conditioning_check.log` passes.
* `gpu/` (interactive job 55447808, `dev` partition, `sh03-17n14`, NVIDIA
  A30 MIG 1g.6gb, 4 CPUs; the node of the `gpu` steps of jobs Z to Z5):
  * `pytest_gpu.log`: 239 passed, 12 skipped (the `SparseTensor` cases;
    `torch_sparse` is not installed in this run). As in job Z5.
  * `test_counts.log`: 23 cases ran on `cuda:0` and passed, including all 9
    reduced-precision and autocast cases. As in job Z5.
  * `pytest_sparse.log`: with the CPU build of `torch_sparse` and the GPU
    hidden, 228 passed, including all 12 `SparseTensor` gradient cases.
  * `example_gpu.log`, `example_cpu.log`, `example_gpu_adjoint.log`: 200
    epochs with `--seed 0`, equal to those of job Z5 (GPU: Val 0.814, Test
    0.816; CPU: Val 0.818, Test 0.815; GPU with `--adjoint`: Val 0.818, Test
    0.816). The example's docstring now records the first two.
  * `example_gpu_checkpoint.log`, `reload_gpu_on_cpu.log`: a checkpoint saved
    on the GPU loads with the GPU hidden and gives the same accuracies
    (largest difference 0.0000).
  * `cov_report.log`: `kuramoto_conv.py` 99% (2 of 364 statements missed,
    lines 972 and 988, the same two statements as in job Z5, where the longer
    docstrings put them at lines 999 and 1015; 2 of 188 branches partial).
    `kuramoto_gnn.py`: 100%.
  * `yaml_check.log`, `yaml_lint.log`: the CI workflow passes `check-yaml`
    and `yamllint` (both logs are empty).
* `ciupstream_full/` (batch job 55451042, `normal` partition, `sh04-01n20`,
  CPU, 4 threads): the steps of the PR's CI workflow
  (`.github/workflows/testing_kuramoto.yml`) in the environment of PyG's setup
  action (`.github/actions/setup`, whose defaults are Python 3.10, PyTorch
  2.12.0 and CPU). Sherlock's CentOS 7 (glibc 2.17) cannot install PyTorch
  2.12 wheels and has no Python 3.10 module, so the steps ran in the
  `python:3.10` Docker image (Debian, with the C++ compiler that
  `torch.compile` needs), unpacked as an Apptainer sandbox and used only with
  `apptainer exec`. Inside it, as on GitHub Actions, `uv` installed the setup
  action's packages (`numpy<2`, `torch==2.12.0` from the CPU index, `pyg-lib`
  from the nightly wheel index, SciPy, and `torch-scatter`/`torch-sparse`
  from the wheels for `torch-2.12.0+cpu`; the full install's `faiss-cpu` and
  `torchvision`, which the Kuramoto tests and examples do not use, were left
  out), then the workflow's `uv pip install -e ".[test]"` and `torchdiffeq`.
  * `setup.log`, `install.log`: Python 3.10.22, PyTorch 2.12.0+cpu, NumPy
    1.26.4, `pyg-lib` 0.10.0.dev20260930, `torch_scatter` 2.1.2,
    `torch_sparse` 0.6.18, `torchdiffeq` 0.2.5, SciPy 1.15.3.
  * `check_installation.log`: the workflow's check passes (`torchdiffeq`
    imports, and `torch_geometric.typing.WITH_TORCH_SPARSE` is true).
  * `pytest.log`: the workflow's test command with `FULL_TEST=1`: 228 passed,
    none skipped (so no test was skipped for a missing `torchdiffeq`), in 44
    seconds.
  * `examples.log`: the workflow's three example commands run (the oscillator
    example with `--steps 5`, and two 2-epoch runs of the classifier with
    `--checkpoint` and with `--adjoint`).
* `ciupstream/` (batch job 55447810, `normal`, `sh04-13n29`): the first run of
  the same steps, in the `python:3.10-slim` image, which has no C++
  compiler. 227 tests passed; `test_compile_kuramoto_conv` failed because
  `torch.compile`'s CPU backend found no compiler (`InvalidCxxCompiler`),
  which GitHub's `ubuntu-latest` runners provide. The examples ran. A second
  attempt with the full image (job 55450638) failed while converting the
  image to a SIF file (`mksquashfs` crashed) before any step ran; its logs are
  not kept here. `ciupstream_full/` unpacks the image as a sandbox instead.
* `blog/` (interactive job 55451887, `dev` partition, `sh04-18n31`, CPU, 4
  threads): job Z5's blog check (`--branch kuramoto-gnn`, the same
  [`../../snippet_test.py`](../../snippet_test.py)) on the blog post at
  `59019f01e` against `529962bbc`, run after `529962bbc` became the head of
  the public `kuramoto-gnn` branch.
  * `snippet_test.log`: `SNIPPETS PASSED`. All 8 code blocks are checked, and
    the installation block clones `-b kuramoto-gnn` and checks out no
    revision. The 20-epoch tutorial reaches 0.816 test accuracy, as in job
    Z5.
  * `branch_head.log`: at the time of the job, the public `kuramoto-gnn`
    branch pointed to `529962bbc`, the commit under test.
  * `medium_blocks.log`: the 8 code blocks of the Medium version equal those
    of `index.html`.
  * `validate_py.log`, `validate_results.json`, `SOURCE_REVISION.json`: the
    blog's `validation/validate.py`. Its results equal job Z5's apart from the
    recorded revision.
  * `compat_recipe.log`: finite logits and gradients.
  * `notebook.log`, `tutorial_executed.ipynb`, `tutorial_numerics.json`:
    `NOTEBOOK PASSED`, with job Z5's numbers apart from the recorded revision.
  * `blog_example.log`: the example command (200 epochs, no seed, so the
    numbers vary between runs): the restored model reaches Val 0.812, Test
    0.822 (job Z5: Val 0.816, Test 0.815).
