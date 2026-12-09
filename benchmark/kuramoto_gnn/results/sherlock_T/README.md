# Job T: coupling K = 4 at smaller step sizes

In the coupling sweep of the [controlled study](../../study/PROTOCOL.md)
(job S, [`../sherlock_S/records/ksweep_*.jsonl`](../sherlock_S/records)),
K = 4 at T = 8 with RK4 at step size 1 reached only 32.2% validation accuracy
on Cora and 26.9% on Actor, far below K = 1 and K = 2. Job T tests whether
the step size causes this. It reruns that point at step sizes 1, 0.5, 0.25
and 0.125, and K = 2 at step size 0.25. Everything else is as in the sweep:
the K = 1 hyperparameters of [`../sherlock_S/records/selected.json`](../sherlock_S/records/selected.json), the tuning seeds
100–102 (one run each), validation accuracy only (`test_acc` is `null`).

This check was added after the study, in answer to a review. It is not part
of the frozen protocol and does not change any of its results.

Sherlock, 2026-12-09: jobs 55284487 (Cora, `sh03-12n03`) and 55284488
(Actor, `sh03-12n09`), each on one GeForce RTX 2080 Ti. Every record carries
layer `8145167d1`, harness `551166abe` and the SHA-256 of protocol v1, as
the sweep does. Local paths in the logs are replaced by `$SCRATCH` and
`$L_SCRATCH_JOB`.

| Path | Contents |
|---|---|
| `records/tasks_*.jsonl` | The 15 tasks per dataset: the sweep's K = 4 tasks with the step size changed, and its K = 2 tasks at step size 0.25 |
| `records/kcheck_*.jsonl` | One record per task, in the same order |
| `status.txt`, `logs/` | Per-job status lines, harness logs, and module and package versions |

## Results

Mean validation accuracy (%) over seeds 100–102, at T = 8. The first row of
each block repeats the sweep and reproduces its per-seed values exactly.

| Dataset | K | Step size | Validation accuracy (per seed) | Mean | Training accuracy |
|---|---:|---:|---|---:|---:|
| Cora | 4 | 1 | 33.2, 31.8, 31.6 | 32.2 | 34.3 |
| Cora | 4 | 0.5 | 81.8, 81.0, 81.2 | 81.3 | 98.6 |
| Cora | 4 | 0.25 | 82.2, 81.6, 82.8 | 82.2 | 98.6 |
| Cora | 4 | 0.125 | 82.2, 81.6, 82.8 | 82.2 | 98.6 |
| Cora | 2 | 0.25 | 81.0, 81.0, 81.2 | 81.1 | 96.2 |
| Actor | 4 | 1 | 27.3, 27.1, 26.4 | 26.9 | 25.5 |
| Actor | 4 | 0.5 | 35.4, 34.2, 35.2 | 34.9 | 42.0 |
| Actor | 4 | 0.25 | 35.4, 34.3, 35.2 | 34.9 | 43.0 |
| Actor | 4 | 0.125 | 35.4, 34.3, 35.4 | 35.1 | 44.8 |
| Actor | 2 | 0.25 | 34.9, 34.3, 35.6 | 34.9 | 51.0 |

For comparison, the sweep at step size 1 gave 81.7 (K = 1) and 81.5 (K = 2)
on Cora, and 37.4 (K = 0), 35.4 (K = 1) and 35.4 (K = 2) on Actor.

* At step size 1, K = 4 does not even fit the training set. Changing only
  the step size restores the accuracy on both datasets, and step size 0.5
  is already enough. The results hardly change below 0.25; on Cora, 0.25
  and 0.125 give identical values.
* With a small enough step, K = 4 is level with K = 1 and K = 2: 82.2% vs.
  81.7% and 81.5% on Cora (three seeds do not separate them), and 34.9–35.1%
  vs. 35.4% on Actor. The collapse of K = 4 in the sweep therefore comes
  from a step size too large for that coupling, not from strong coupling as
  such. On Actor, accuracy still falls from K = 0 to the larger couplings.
* K = 2 changes little between step sizes 1 and 0.25 (−0.4 points on Cora,
  −0.5 on Actor).
* With normalized attention, the coupling's Jacobian can have eigenvalues of
  magnitude up to 2K, and RK4 is stable on the negative real axis up to
  about 2.79. That worst case predicts a failure at step size 0.5 as well
  (0.5 · 2 · 4 = 4), which did not happen: either the trained coupling stays
  well below the worst case, or exceeding it does little harm over 16 steps.
  We did not test which. Either way, the bound does not tell which step size
  suffices.

The main runs use K = 1 at step size 1, which this check does not touch. Job
S's step check covers them: halving the step changes the test accuracy of
KuramotoGNN-8 by −0.07 points on Cora and +0.03 on Actor, and that of
KuramotoGNN-32 by 0.00 and +0.11 (paired means over 10 runs; see
[`../sherlock_S/report/comparisons.md`](../sherlock_S/report/comparisons.md)).

To rerun one dataset, from the study's environment:

```bash
python benchmark/kuramoto_gnn/study/study.py run \
  --tasks benchmark/kuramoto_gnn/results/sherlock_T/records/tasks_cora.jsonl \
  --out kcheck_cora.jsonl
```
