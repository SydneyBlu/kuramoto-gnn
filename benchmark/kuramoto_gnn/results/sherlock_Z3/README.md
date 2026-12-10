# Job Z3: validation of `d6a2db7da`

`d6a2db7da` is an intermediate state of the final code. It adds six commits
to `cc5a7d466`, the code of job Z2:
* `07a0fd44a`: edge weights are cast to the dtype of `x` before duplicate
  edges are merged, so duplicates are summed in that dtype. On graphs without
  nodes or edges, the gradients of edge weights and attention parameters are
  zero instead of missing. New test: `test_kuramoto_conv_edge_weight_dtype_duplicates`.
* `1fddee816`: the attention coefficients stay float32 under
  `torch.autocast` on any device, not only on CUDA. The attention-overflow
  test now runs on every test device.
* `84bcc9589`: `omega` and `return_attention_weights` are keyword-only in
  `KuramotoConv.forward`. New test: `test_kuramoto_conv_keyword_only_arguments`.
* `7fc5f92a3`: `repr` shows only the options that apply; docstrings.
* `211a4b630`: the oscillator example rejects invalid arguments with exit
  code 2; the CHANGELOG lists both examples.
* `d6a2db7da`: `forward` checks `decomposed_layers` and rejects negative
  `batch` entries in eager mode; docstrings.

The final code, `328874e26`, adds four more commits. Job Z3b validated it
with the same steps; see [`../sherlock_Z3b/README.md`](../sherlock_Z3b/README.md).
Job Z3 is kept as the record of this intermediate state.

Job Z3 reran job Z2's `validate` and `gpu` steps. It did not run the blog
check (it needs the final code on the public branch) or PyG's whole test
suite (the commits change no PyG module outside `torch_geometric/contrib`).
Jobs ran on Sherlock on 2026-12-10 with the same modules, packages and
virtual environment as job Z2 (Python 3.14.2, PyTorch 2.10.0, torchdiffeq
0.2.5; as before, only the `versions.log` of `gpu/` lists torchdiffeq). Job
paths in the logs read `$L_SCRATCH_JOB`, `$SCRATCH` and `$HOME`.

* `validate/` (batch job 55398825, `normal` partition, `sh02-01n48`, CPU, 4
  threads): job Z2's validation script, with every step's exit code as in job
  Z2.
  * `pytest.log`, `sparse_pytest.log`: 216 passed and 12 skipped (the
    `SparseTensor` gradient cases) without `torch_sparse`; 228 passed with
    `torch_sparse` 0.6.18. Job Z2 had 214 and 226; the difference is the two
    new tests.
  * `mypy_compare.log`: the same 9 errors in the PR tree and in its base
    `ea2c5f62d`, none from the PR. `mypy_strict.log`,
    `sparse_mypy_strict.log`: strict `mypy` on the two modules finds no
    issues, with and without `torch_sparse`.
  * `sphinx_compare.log`: no documentation warnings that the base lacks, and
    none in the PR's files.
  * `precommit.log`: every hook passed and changed no file. `lint_*.log`: as
    in job Z2, with the same `isort` false positive on
    `torch_geometric/contrib/nn/models/__init__.py`.
  * `example*.log`: as in job Z2. Two runs with `--seed 0` log identical
    epochs, which equal job Z2's. The `example`, `example_sparse` and
    `example_sparse_backend` runs have no seed, so their numbers vary from
    run to run.
  * `example_oscillators_*.log`: two runs with the same output lines, equal
    to job Z2's apart from wall times (order parameter 0.2541 at K = 0.05
    and 0.9364 at K = 1; coupling 1.5038 recovered for a true 1.5).
  * `benchmark_imports.log`: the 61 PyG names that the 26 scripts of this
    branch import exist in the PR tree. `duplicate_edges.log`: no graph of
    the experiments has duplicate edges.
  * `sparse_tensor_check.log`: the same 5 deliberately ill-conditioned
    comparisons as in jobs S, W, Z and Z2 miss its threshold. The amounts
    (2.5e-9, 2.1e-9 and 2.1e-6) equal job Z's, which also ran on an `sh02`
    node. `sparse_conditioning_check.log` passes.
* `gpu/` (interactive job 55398823, `dev` partition, `sh03-17n14`, NVIDIA
  A30 MIG 1g.6gb, 4 CPUs):
  * `pytest_gpu.log`: 239 passed, 12 skipped (the `SparseTensor` cases;
    `torch_sparse` is not installed in this run). Job Z2 had 229: the 8
    attention-overflow cases now also run on `cuda:0`, and the two new tests
    are added.
  * `test_counts.log`: 23 cases ran on `cuda:0` and passed, including all 9
    reduced-precision and autocast cases.
  * `pytest_sparse.log`: with the CPU build of `torch_sparse` and the GPU
    hidden, 228 passed, including all 12 `SparseTensor` gradient cases.
  * `test_compile_kuramoto_conv` passes in both runs.
  * `example_gpu.log`, `example_cpu.log`: 200 epochs with `--seed 0`, equal
    to job Z2's (GPU: Val 0.814, Test 0.816; CPU: Val 0.818, Test 0.815).
  * `cov_report.log`: `kuramoto_conv.py` 99% (2 of 363 statements missed,
    lines 1027 and 1043, the same two statements as in job Z2; 3 of 188
    branches partial, one of them the new `batch` check, `796->802`).
    `kuramoto_gnn.py`: 100%.
  * `yaml_check.log`, `yaml_lint.log`: the CI workflow passes `check-yaml`
    and `yamllint` (both logs are empty).
