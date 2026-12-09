# KuramotoGNN Pre-registered Study Harness

Implements the experiment protocol in [PROTOCOL.md](PROTOCOL.md).
Run all commands from the repository root with `PYTHONPATH=$PWD` and
`LAYER_COMMIT` set to the `kuramoto-gnn` layer commit hash (if unset,
`"unset"` is stored and a warning is printed once to `stderr`):

```bash
export PYTHONPATH=$PWD
export LAYER_COMMIT=<layer-commit-sha>
```

## Training budget and resumability

`study.py plan` sets `max_epochs = 1000` and `patience = 200` on every task:
training stops when validation accuracy has not improved for 200 consecutive
epochs, and the earliest epoch with the best validation accuracy is restored.
For smoke tests only, `study.py run --epochs N --patience M` overrides the
planned budget before deduplication keys (`task_key`, which includes
`max_epochs`, `patience`, `seed`, and `split`) are computed.

## Run counts per phase

Verified from `study.py plan`:

| Phase | Formula | Cora | Actor | Total |
|---|---|---:|---:|---:|
| `pilot` | 15 configs × 1 run (`r = 0`) | 15 | 15 | 30 |
| `tune` | 13 configs × 8 grid combos × 3 runs | 312 | 312 | 624 |
| `final` | 15 configs × 10 runs (`r = 0..9`) | 150 | 150 | 300 |
| `ksweep` | 6 couplings × 3 tuning runs (`T = 8`) | 18 | 18 | 36 |
| `cost` | 15 configs × 1 dedicated pass | 15 | 15 | 30 |

## Workflow: pilot → freeze → tune → select → final → cost → report

Keep task plans in `results/plans/` and use shard names
`results/<phase>_<dataset>_s<i>of<n>.jsonl` so result globs never match
task-plan files.

### 1. Pilot (debugging and cost check)

```bash
mkdir -p results/plans
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py plan \
    --phase pilot --dataset "$ds" > "results/plans/pilot_${ds}_tasks.jsonl"
  python benchmark/kuramoto_gnn/study/study.py run \
    --tasks "results/plans/pilot_${ds}_tasks.jsonl" \
    --out "results/pilot_${ds}.jsonl"
  python benchmark/kuramoto_gnn/study/study.py cost \
    --dataset "$ds" --out "results/cost_pilot_${ds}.jsonl"
done
```

### 2. Freeze protocol

After reviewing pilot logs for crashes, NaNs, or runtime issues, freeze
`PROTOCOL.md` as v1 and commit before launching any tuning runs. Every
output record stores `protocol_sha256` and `harness_commit`.

### 3. Tuning (validation only; `test_acc` is `null`)

Tasks can be sharded across `N` workers using 0-based `--shard i/N`
(`0 <= i < N`) and resumed safely: re-running skips tasks whose key already
has `status: "ok"` in `--out`.

```bash
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py plan \
    --phase tune --dataset "$ds" > "results/plans/tune_${ds}_tasks.jsonl"
  # Example with 4 shards (i = 0, 1, 2, 3):
  for i in 0 1 2 3; do
    python benchmark/kuramoto_gnn/study/study.py run \
      --tasks "results/plans/tune_${ds}_tasks.jsonl" \
      --out "results/tune_${ds}_s${i}of4.jsonl" --shard "${i}/4"
  done
done
```

### 4. Hyperparameter selection

`report.py select` skips non-run lines without `status`, uses only
`phase == "tune"` records, and requires runs `{0, 1, 2}` for every
`(dataset, configuration, grid point)` after deduplication (failed runs count
as present with validation accuracy `0`). If any run is missing, it prints
the missing list and exits non-zero without writing `--out`, unless
`--allow_incomplete` is passed.

```bash
python benchmark/kuramoto_gnn/study/report.py select \
  --tune results/tune_cora_s*of*.jsonl results/tune_actor_s*of*.jsonl \
  --out results/selected.json
```

### 5. Final evaluation runs (`r = 0..9`)

```bash
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py plan \
    --phase final --dataset "$ds" --selected results/selected.json \
    > "results/plans/final_${ds}_tasks.jsonl"
  python benchmark/kuramoto_gnn/study/study.py run \
    --tasks "results/plans/final_${ds}_tasks.jsonl" \
    --out "results/final_${ds}_s0of1.jsonl" --shard 0/1
done
```

### 6. Dedicated computation cost pass (PROTOCOL Section 6.3)

Run on one dedicated GPU with no competing jobs:

```bash
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py cost \
    --dataset "$ds" --selected results/selected.json \
    --out "results/cost_final_${ds}.jsonl"
done
```

### 7. Conditional K-sweep (`T = 8`, tuning runs only)

```bash
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py plan \
    --phase ksweep --dataset "$ds" --selected results/selected.json \
    > "results/plans/ksweep_${ds}_tasks.jsonl"
  python benchmark/kuramoto_gnn/study/study.py run \
    --tasks "results/plans/ksweep_${ds}_tasks.jsonl" \
    --out "results/ksweep_${ds}_s0of1.jsonl" --shard 0/1
done
```

### 8. Tables, paired bootstrap CIs, and figures

```bash
python benchmark/kuramoto_gnn/study/report.py summarize \
  --final results/final_cora_s*of*.jsonl results/final_actor_s*of*.jsonl \
  --cost results/cost_final_cora.jsonl results/cost_final_actor.jsonl \
  --ksweep results/ksweep_cora_s*of*.jsonl results/ksweep_actor_s*of*.jsonl \
  --outdir results/report

python benchmark/kuramoto_gnn/study/report.py figures \
  --final results/final_cora_s*of*.jsonl results/final_actor_s*of*.jsonl \
  --cost results/cost_final_cora.jsonl results/cost_final_actor.jsonl \
  --outdir results/report
```

## Unit tests

```bash
python3 -m pytest benchmark/kuramoto_gnn/study/test_metrics.py
```
