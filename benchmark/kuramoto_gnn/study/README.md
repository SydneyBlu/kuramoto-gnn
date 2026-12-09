# KuramotoGNN Pre-registered Study Harness

Implements the experiment protocol in [PROTOCOL.md](PROTOCOL.md).
Run all commands from the repository root with `PYTHONPATH=$PWD` and
`LAYER_COMMIT` set to the `kuramoto-gnn` layer commit hash:

```bash
export PYTHONPATH=$PWD
export LAYER_COMMIT=<layer-commit-sha>
```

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

### 1. Pilot (debugging and cost check)

```bash
mkdir -p results/study
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py plan \
    --phase pilot --dataset "$ds" > "results/study/pilot_${ds}_tasks.jsonl"
  python benchmark/kuramoto_gnn/study/study.py run \
    --tasks "results/study/pilot_${ds}_tasks.jsonl" \
    --out "results/study/pilot_${ds}.jsonl"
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
    --phase tune --dataset "$ds" > "results/study/tune_${ds}_tasks.jsonl"
  # Example with 4 shards (i = 0, 1, 2, 3):
  python benchmark/kuramoto_gnn/study/study.py run \
    --tasks "results/study/tune_${ds}_tasks.jsonl" \
    --out "results/study/tune_${ds}_shard0.jsonl" --shard 0/4
done
```

### 4. Hyperparameter selection

```bash
python benchmark/kuramoto_gnn/study/report.py select \
  --tune results/study/tune_cora*.jsonl results/study/tune_actor*.jsonl \
  --out results/study/selected.json
```

### 5. Final evaluation runs (`r = 0..9`)

```bash
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py plan \
    --phase final --dataset "$ds" --selected results/study/selected.json \
    > "results/study/final_${ds}_tasks.jsonl"
  python benchmark/kuramoto_gnn/study/study.py run \
    --tasks "results/study/final_${ds}_tasks.jsonl" \
    --out "results/study/final_${ds}.jsonl"
done
```

### 6. Dedicated computation cost pass (PROTOCOL Section 6.3)

Run on one dedicated GPU with no competing jobs:

```bash
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py cost \
    --dataset "$ds" --selected results/study/selected.json \
    --out "results/study/cost_${ds}.jsonl"
done
```

### 7. Conditional K-sweep (`T = 8`, tuning runs only)

```bash
for ds in cora actor; do
  python benchmark/kuramoto_gnn/study/study.py plan \
    --phase ksweep --dataset "$ds" --selected results/study/selected.json \
    > "results/study/ksweep_${ds}_tasks.jsonl"
  python benchmark/kuramoto_gnn/study/study.py run \
    --tasks "results/study/ksweep_${ds}_tasks.jsonl" \
    --out "results/study/ksweep_${ds}.jsonl"
done
```

### 8. Tables, paired bootstrap CIs, and figures

```bash
python benchmark/kuramoto_gnn/study/report.py summarize \
  --final results/study/final_cora.jsonl results/study/final_actor.jsonl \
  --cost results/study/cost_cora.jsonl results/study/cost_actor.jsonl \
  --ksweep results/study/ksweep_cora.jsonl results/study/ksweep_actor.jsonl \
  --outdir results/study/report

python benchmark/kuramoto_gnn/study/report.py figures \
  --final results/study/final_cora.jsonl results/study/final_actor.jsonl \
  --cost results/study/cost_cora.jsonl results/study/cost_actor.jsonl \
  --outdir results/study/report
```

## Unit tests

```bash
python3 -m pytest benchmark/kuramoto_gnn/study/test_metrics.py
```
