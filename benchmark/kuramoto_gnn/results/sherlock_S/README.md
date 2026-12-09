# Job S: the controlled study

Raw records and logs of the study defined in
[`study/PROTOCOL.md`](../../study/PROTOCOL.md), run on Sherlock on
2026-12-09 (one RTX 2080 Ti per job). Local paths in the logs are replaced by
`$HOME`, `$SCRATCH` and `$L_SCRATCH_JOB`.

| Path | Contents |
|---|---|
| `records/pilot_*.jsonl`, `records/cost_pilot_*.jsonl` | Pilot: 15 configurations × 1 run per dataset, before the protocol was frozen |
| `records/tune_*.jsonl` | Tuning: 624 runs (13 configurations × 8 grid points × 3 runs per dataset) |
| `records/selected.json` | Hyperparameters chosen from the tuning runs (validation accuracy only) |
| `records/final_*.jsonl` | Final runs: 15 configurations × 10 runs per dataset (300 runs) |
| `records/ksweep_*.jsonl` | Coupling sweep at T = 8: 6 values of K × 3 tuning runs per dataset (36 runs) |
| `records/cost_final_*.jsonl` | One dedicated timing and memory pass per configuration (30 passes) |
| `status.txt`, `logs/` | Per-job status lines and harness logs |
| `validate/` | Validation job 55243430 of the layer at `8145167d1` |
| `validate3/` | Job 55284731: the `torch_sparse` checks re-run on `8145167d1` |
| `report/` | Tables and Figures A–C written by `study/report.py` |
| `blog_figures/` | Figures 11–13 of the blog, written by `study/blog_figures.py` |

Every record stores `protocol_sha256`, `harness_commit` and `layer_commit`.
All records used the layer at `8145167d1`. The tuning, final, K-sweep and
final cost records carry harness `551166abe` and the hash of the frozen
`PROTOCOL.md` of that commit; later commits only add entries to its
Section 11, so the current file hashes differently. The pilot records carry
harness `55a592b13`, before the fixes that followed the pilot.

## Regenerating the report

From the repository root, with `PYTHONPATH=benchmark/kuramoto_gnn` and
`R=benchmark/kuramoto_gnn/results/sherlock_S`:

```bash
python benchmark/kuramoto_gnn/study/report.py select \
  --tune $R/records/tune_*.jsonl --out selected.json
python benchmark/kuramoto_gnn/study/report.py summarize \
  --final $R/records/final_*.jsonl --cost $R/records/cost_final_*.jsonl \
  --ksweep $R/records/ksweep_*.jsonl --outdir $R/report
python benchmark/kuramoto_gnn/study/report.py figures \
  --final $R/records/final_*.jsonl --cost $R/records/cost_final_*.jsonl \
  --outdir $R/report
python benchmark/kuramoto_gnn/study/blog_figures.py \
  --final $R/records/final_*.jsonl --cost $R/records/cost_final_*.jsonl \
  --outdir $R/blog_figures
```

`select` reproduces `records/selected.json` up to key order, and the tables
and blog figures come out byte-identical.

## Validation jobs

The non-zero exits in `validate/status.txt` (job 55243430) do not come from
the layer:

* `mypy_pyg`, `mypy_base`, `sphinx_pyg` and `sphinx_base` fail on the base
  commit as well; the comparisons (`mypy_compare`, `sphinx_compare`) pass.
* `sparse_tensor_check` fails the same five cases, with the same
  differences (at most 2.1 × 10⁻⁶ in the logits), as in jobs F, I and O.
* `lint_isort` reports `contrib/nn/models/__init__.py`, which the
  repository's isort settings skip.
* `sparse_conditioning_check.py` calls the internal `edge_updater`, which
  takes `batch` as a required argument after the fix to the squareplus
  shift. The script now passes `batch=None` (see job 55284731 below).

pytest (60 tests) and both runs of the example pass.

Job 55284731 (`validate3/`) re-ran the `torch_sparse` path on `8145167d1`,
with the same modules and build as job 55243430 and the check scripts of
this branch:

* The tests pass with `torch_sparse` installed (60 tests).
* `sparse_tensor_check` fails the same five cases as before, with the
  same differences.
* `sparse_conditioning_check` runs and explains these cases. They are the
  configurations in which a node's coupling coefficients sum to far more
  than one: 34.8 with attention normalized over source nodes, 87.6 with
  random edge weights. With RK4 at step size 1, outputs for sparse inputs
  differ from those for `edge_index` inputs by up to 2 × 10⁻⁹ (source
  normalization) and 2 × 10⁻⁶ (edge weights). These differences are of the
  same order as the change of the `edge_index` output itself when the input
  features are perturbed by a relative 10⁻¹⁵ (1 × 10⁻⁹ and 2 × 10⁻⁶). With a single Euler step, or RK4 at step size 0.02,
  all differences are below 3 × 10⁻¹⁵. The five cases therefore reflect
  the conditioning of the integration at step size 1, not an error in the
  sparse path.
