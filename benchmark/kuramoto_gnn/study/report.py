"""Analysis, selection, tables, and figures for the KuramotoGNN study.

Subcommands:
    select: Pick best tuning hyperparameters per (dataset, configuration).
    summarize: Produce Markdown/CSV tables, paired CIs, and K-sweep check.
    figures: Generate Figures A, B, and C as PNG and PDF.
"""
import argparse
import csv
import json
import math
import os
import os.path as osp
import sys

import numpy as np

STUDY_DIR = osp.dirname(osp.realpath(__file__))
BENCH_DIR = osp.dirname(STUDY_DIR)
for _path in (STUDY_DIR, BENCH_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from plot_style import TEXT, TEXT_SECONDARY, setup  # noqa: E402

TUNING_GRID = tuple(
    (lr, wd, dropout)
    for lr in (0.01, 0.005)
    for wd in (5e-4, 5e-5)
    for dropout in (0.2, 0.5)
)
EXPECTED_TUNED_CONFIGS = (
    ["mlp"]
    + [f"gcn-{d}" for d in (2, 4, 8, 16)]
    + [f"kuramoto-{t}" for t in (4, 8, 16, 32)]
    + [f"k0-{t}" for t in (4, 8, 16, 32)]
)
EXPECTED_FINAL_CONFIGS = (
    ["mlp"]
    + [f"gcn-{d}" for d in (2, 4, 8, 16)]
    + [
        "kuramoto-4",
        "kuramoto-8",
        "kuramoto-8-s0.5",
        "kuramoto-16",
        "kuramoto-32",
        "kuramoto-32-s0.5",
    ]
    + [f"k0-{t}" for t in (4, 8, 16, 32)]
)
SUMMARY_METRICS = (
    "test_acc",
    "val_acc",
    "train_acc",
    "train_loss_eval",
    "best_epoch",
    "epochs_run",
    "S",
    "R",
    "J",
    "dirichlet",
    "mad",
    "zero_rows",
    "wall_time_total",
    "wall_time_to_best",
)
FINITE_COUNT_METRICS = ("S", "R", "J")
STATIC_FIELDS = (
    "params_total",
    "params_with_grad",
    "propagations_per_forward",
    "homophily",
)
COST_FIELDS = (
    "train_time_per_epoch",
    "infer_time",
    "train_peak_mem_mib",
    "train_peak_abs_mib",
    "infer_peak_mem_mib",
    "infer_peak_abs_mib",
)
FAMILY_STYLE = {
    "mlp": ("#666666", "P", "MLP"),
    "gcn": ("#f2a600", "^", "GCN"),
    "kuramoto": ("#257de0", "o", "KuramotoGNN (K=1)"),
    "kuramoto_s05": ("#134e96", "D", "KuramotoGNN (step 0.5)"),
    "k0": ("#f47230", "s", "K0 (K=0)"),
}


DATASET_ORDER = ("cora", "actor")


def _dataset_sort_key(name):
    """Order Cora first, then Actor, then unknown datasets alphabetically."""
    low = name.lower()
    if low in DATASET_ORDER:
        return (0, DATASET_ORDER.index(low), name)
    return (1, 0, name)


def config_name(rec):
    """Return canonical configuration name for a run or cost record."""
    if rec.get("config"):
        return rec["config"]
    model = rec["model"]
    if model == "mlp":
        return "mlp"
    if model == "gcn":
        return f"gcn-{int(rec['depth'])}"
    t_str = f"{float(rec['time']):g}"
    if model == "k0":
        return f"k0-{t_str}"
    if model == "kuramoto":
        step = float(rec["step_size"])
        if math.isclose(step, 1.0):
            return f"kuramoto-{t_str}"
        return f"kuramoto-{t_str}-s{step:g}"
    raise ValueError(f"Unknown model: {model}")


def load_jsonl(paths):
    """Read JSON-lines run records, skipping lines without ``status``."""
    records = []
    skipped = 0
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "status" not in rec or rec["status"] is None:
                    skipped += 1
                    continue
                records.append(rec)
    if skipped:
        print(f"Skipped {skipped} non-run line(s) without status.")
    return records


RUN_KEY_FIELDS = (
    "phase", "dataset", "model", "depth", "time", "step_size", "coupling",
    "lr", "wd", "dropout", "run", "seed", "split", "max_epochs", "patience",
)


def dedupe_runs(records):
    """Keep one record per run, since `study.py run` retries failed runs.

    The last successful attempt of a run wins; a run without any successful
    attempt keeps its last failed record. Each kept record gets the number
    of attempts in ``attempts``.
    """
    groups = {}
    for rec in records:
        key = tuple(json.dumps(rec.get(f)) for f in RUN_KEY_FIELDS)
        groups.setdefault(key, []).append(rec)
    kept = []
    for recs in groups.values():
        ok = [r for r in recs if r.get("status") == "ok"]
        rec = dict(ok[-1] if ok else recs[-1])
        rec["attempts"] = len(recs)
        kept.append(rec)
    return kept


def _hp_match(rec, lr, wd, dropout):
    return (
        math.isclose(float(rec["lr"]), lr, rel_tol=1e-9, abs_tol=1e-12)
        and math.isclose(float(rec["wd"]), wd, rel_tol=1e-9, abs_tol=1e-12)
        and math.isclose(
            float(rec["dropout"]), dropout, rel_tol=1e-9, abs_tol=1e-12
        )
    )


def _config_sort_key(name):
    if name in EXPECTED_FINAL_CONFIGS:
        return (0, EXPECTED_FINAL_CONFIGS.index(name), name)
    return (1, 0, name)


def cmd_select(args):
    """Select best tuning hyperparameters per (dataset, configuration)."""
    tune_recs = [r for r in load_jsonl(args.tune) if r.get("phase") == "tune"]
    records = dedupe_runs(tune_recs)
    by_ds = {}
    for rec in records:
        by_ds.setdefault(rec["dataset"], []).append(rec)

    selected = {}
    missing_issues = []
    fail_warnings = []
    expected_runs = {0, 1, 2}

    if not by_ds:
        missing_issues.append("No tuning records (phase == 'tune') found.")

    for dataset in sorted(by_ds, key=_dataset_sort_key):
        ds_recs = by_ds[dataset]
        configs = sorted(
            {config_name(r) for r in ds_recs}, key=_config_sort_key
        )
        for exp in EXPECTED_TUNED_CONFIGS:
            if exp not in configs:
                missing_issues.append(
                    f"{dataset}/{exp}: missing completely (0/24)"
                )

        selected[dataset] = {}
        print(f"== Selection: {dataset} ==")
        print(
            f"{'config':16s} {'lr':>6s} {'wd':>7s} {'drop':>5s} "
            f"{'val_acc':>8s} {'ok/tot':>7s}"
        )
        for cfg in configs:
            cfg_recs = [r for r in ds_recs if config_name(r) == cfg]
            n_total = len(cfg_recs)
            n_ok_all = sum(1 for r in cfg_recs if r.get("status") == "ok")
            n_fail_all = n_total - n_ok_all
            if n_fail_all > 0:
                fail_warnings.append(
                    f"{dataset}/{cfg}: {n_fail_all} failed run(s) "
                    f"(counted as 0)"
                )

            best_hp = None
            best_mean = -1.0
            best_counts = (0, 0)
            for lr, wd, dropout in TUNING_GRID:
                matches = [
                    r for r in cfg_recs if _hp_match(r, lr, wd, dropout)
                ]
                run_ids = [int(r["run"]) for r in matches]
                missing_runs = sorted(expected_runs - set(run_ids))
                if missing_runs:
                    missing_issues.append(
                        f"{dataset}/{cfg} "
                        f"(lr={lr:g}, wd={wd:g}, dropout={dropout:g}): "
                        f"missing runs {missing_runs}"
                    )
                if len(run_ids) != len(set(run_ids)):
                    missing_issues.append(
                        f"{dataset}/{cfg} "
                        f"(lr={lr:g}, wd={wd:g}, dropout={dropout:g}): "
                        f"duplicate run ids after dedupe"
                    )
                # A failed run (NaN loss, out of memory) counts as validation
                # accuracy 0, so that unstable settings are not selected on
                # the runs that happened to succeed (PROTOCOL Section 7):
                vals = [
                    float(r["val_acc"])
                    if r.get("status") == "ok" and r.get("val_acc") is not None
                    else 0.0 for r in matches
                ]
                if not vals:
                    continue
                mean_val = float(np.mean(vals))
                n_ok = sum(1 for r in matches if r.get("status") == "ok")
                if best_hp is None or mean_val > best_mean:
                    best_mean = mean_val
                    best_hp = (lr, wd, dropout)
                    best_counts = (n_ok, len(matches))

            if best_hp is None:
                print(f"{cfg:16s} {'(no successful runs)'}")
                continue

            lr, wd, dropout = best_hp
            selected[dataset][cfg] = dict(
                lr=lr,
                wd=wd,
                dropout=dropout,
                mean_val_acc=best_mean,
                n_ok=best_counts[0],
                n_total=n_total,
                n_fail=n_fail_all,
            )
            print(
                f"{cfg:16s} {lr:6.4g} {wd:7.1e} {dropout:5.2f} "
                f"{100.0 * best_mean:7.2f}% {n_ok_all:3d}/{n_total:<3d}"
            )

    if fail_warnings:
        print("\nWarnings (failed tuning runs):")
        for msg in fail_warnings:
            print(f"  - {msg}")

    if missing_issues:
        print("\nIncomplete tuning runs:")
        for msg in missing_issues:
            print(f"  - {msg}")
        if not args.allow_incomplete:
            print(
                f"Refusing to write {args.out} due to incomplete tuning "
                "(pass --allow_incomplete to override).",
                file=sys.stderr,
            )
            sys.exit(1)

    out_dir = osp.dirname(osp.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(selected, f, indent=2)
    print(f"Wrote {args.out}")


def _finite_values(values):
    return [
        float(v)
        for v in values
        if v is not None and math.isfinite(float(v))
    ]


def _mean_std(values):
    clean = _finite_values(values)
    if not clean:
        return float("nan"), float("nan")
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) >= 2 else float("nan")
    return mean, std


def _fmt_pm(mean, std, scale=1.0, fmt=".3f"):
    if not math.isfinite(mean):
        return "nan"
    m_str = format(mean * scale, fmt)
    if not math.isfinite(std):
        return f"{m_str} ± nan"
    s_str = format(std * scale, fmt)
    return f"{m_str} ± {s_str}"


def paired_bootstrap(vals_a, vals_b, n_boot=10000, seed=0):
    """Compute paired mean diff, 95% percentile bootstrap CI, and wins."""
    common = sorted(set(vals_a) & set(vals_b))
    if not common:
        return dict(
            n_pairs=0,
            mean_diff=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            wins_a=0,
            wins_b=0,
            ties=0,
        )
    diffs = np.array(
        [vals_a[r] - vals_b[r] for r in common], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    return dict(
        n_pairs=len(diffs),
        mean_diff=float(np.mean(diffs)),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        wins_a=int(np.sum(diffs > 0)),
        wins_b=int(np.sum(diffs < 0)),
        ties=int(np.sum(diffs == 0)),
    )


def _build_comparison_pairs(configs):
    """Build the ordered list of protocol-specified comparison pairs."""
    pairs = []
    kuramoto_ts = []
    k0_ts = []
    step_half_ts = []
    for cfg in configs:
        if cfg.startswith("kuramoto-") and "-s" not in cfg:
            kuramoto_ts.append(cfg.split("-")[1])
        elif cfg.startswith("kuramoto-") and cfg.endswith("-s0.5"):
            step_half_ts.append(cfg.split("-")[1])
        elif cfg.startswith("k0-"):
            k0_ts.append(cfg.split("-")[1])

    for t_str in kuramoto_ts:
        k_cfg = f"kuramoto-{t_str}"
        if f"k0-{t_str}" in configs:
            pairs.append((k_cfg, f"k0-{t_str}"))
        if "mlp" in configs:
            pairs.append((k_cfg, "mlp"))
        for depth in (2, 4, 8, 16):
            gcn_cfg = f"gcn-{depth}"
            if gcn_cfg in configs:
                pairs.append((k_cfg, gcn_cfg))

    for t_str in k0_ts:
        if "mlp" in configs:
            pairs.append((f"k0-{t_str}", "mlp"))

    for t_str in step_half_ts:
        if t_str in ("8", "32") and f"kuramoto-{t_str}" in configs:
            pairs.append((f"kuramoto-{t_str}-s0.5", f"kuramoto-{t_str}"))

    return pairs


def _summarize_ksweep(ksweep_recs, outdir):
    """Write K-sweep summary and check the > 2 pp trigger (Section 10)."""
    by_ds = {}
    for rec in ksweep_recs:
        if rec.get("phase") == "ksweep":
            by_ds.setdefault(rec["dataset"], []).append(rec)

    csv_rows = []
    md_lines = ["## K-sweep summary (PROTOCOL Section 10)", ""]
    any_triggered = False

    for dataset in sorted(by_ds, key=_dataset_sort_key):
        ds_recs = by_ds[dataset]
        ks = sorted({float(r["coupling"]) for r in ds_recs})
        means = []
        md_lines.append(f"### {dataset}")
        md_lines.append("")
        md_lines.append(
            "| K | ok / total | fail | val_acc (fail=0, %) | "
            "val_acc (ok-only, %) |"
        )
        md_lines.append("|---:|---:|---:|---:|---:|")
        for k_val in ks:
            k_recs = [
                r
                for r in ds_recs
                if math.isclose(float(r["coupling"]), k_val, rel_tol=1e-9)
            ]
            all_vals = [
                float(r["val_acc"])
                if r.get("status") == "ok" and r.get("val_acc") is not None
                else 0.0
                for r in k_recs
            ]
            ok_vals = [
                float(r["val_acc"])
                for r in k_recs
                if r.get("status") == "ok" and r.get("val_acc") is not None
            ]
            mean_all, std_all = _mean_std(all_vals)
            mean_ok, std_ok = _mean_std(ok_vals)
            if math.isfinite(mean_all):
                means.append(mean_all)
            n_ok = len(ok_vals)
            n_tot = len(k_recs)
            n_fail = n_tot - n_ok
            md_lines.append(
                f"| {k_val:g} | {n_ok}/{n_tot} | {n_fail} | "
                f"{_fmt_pm(mean_all, std_all, scale=100.0, fmt='.2f')} | "
                f"{_fmt_pm(mean_ok, std_ok, scale=100.0, fmt='.2f')} |"
            )
            csv_rows.append(
                dict(
                    dataset=dataset,
                    coupling=k_val,
                    n_runs=n_tot,
                    n_ok=n_ok,
                    n_fail=n_fail,
                    val_acc_mean=mean_all,
                    val_acc_std=std_all,
                    val_acc_ok_mean=mean_ok,
                    val_acc_ok_std=std_ok,
                )
            )
        span_pp = (
            (max(means) - min(means)) * 100.0
            if len(means) >= 2
            else float("nan")
        )
        triggered = math.isfinite(span_pp) and span_pp > 2.0
        any_triggered = any_triggered or triggered
        md_lines.append("")
        md_lines.append(
            f"- Validation accuracy span across K (fail=0): "
            f"**{span_pp:.2f} pp** "
            f"(trigger > 2.00 pp: **{'YES' if triggered else 'NO'}**)"
        )
        md_lines.append("")

    md_lines.append(
        f"**Overall Section 10 trigger:** "
        f"{'TRIGGERED' if any_triggered else 'NOT TRIGGERED'}"
    )
    md_lines.append("")

    csv_path = osp.join(outdir, "ksweep.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "coupling",
                "n_runs",
                "n_ok",
                "n_fail",
                "val_acc_mean",
                "val_acc_std",
                "val_acc_ok_mean",
                "val_acc_ok_std",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    md_path = osp.join(outdir, "ksweep.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    return md_lines


def _validate_final_groups(final_recs):
    """Ensure each (dataset, config) has one HP setting and unique run ids."""
    groups = {}
    for rec in final_recs:
        key = (rec["dataset"], config_name(rec))
        groups.setdefault(key, []).append(rec)
    for (dataset, cfg), recs in sorted(groups.items()):
        lr0 = float(recs[0]["lr"])
        wd0 = float(recs[0]["wd"])
        drop0 = float(recs[0]["dropout"])
        for rec in recs[1:]:
            if not _hp_match(rec, lr0, wd0, drop0):
                raise ValueError(
                    f"{dataset}/{cfg}: multiple (lr, wd, dropout) settings "
                    f"in final records"
                )
        run_ids = [int(r["run"]) for r in recs]
        if len(run_ids) != len(set(run_ids)):
            raise ValueError(
                f"{dataset}/{cfg}: duplicate run id(s) after dedupe: "
                f"{sorted(run_ids)}"
            )


def _fmt_metric_n(mean, std, n_fin, n_ok, fmt=".3f"):
    text = _fmt_pm(mean, std, fmt=fmt)
    if n_fin < n_ok:
        return f"{text} (n={n_fin})"
    return text


def _fmt_opt(val, fmt=".1f"):
    if val is None or not math.isfinite(float(val)):
        return "n/a"
    return format(float(val), fmt)


def cmd_summarize(args):
    """Write summary CSV/Markdown, paired bootstrap CIs, and K-sweep check."""
    os.makedirs(args.outdir, exist_ok=True)
    raw_final = dedupe_runs(load_jsonl(args.final))
    final_recs = [r for r in raw_final if r.get("phase") == "final"]
    _validate_final_groups(final_recs)
    ksweep_src = (
        dedupe_runs(load_jsonl(args.ksweep))
        if args.ksweep
        else raw_final
    )
    ksweep_recs = [r for r in ksweep_src if r.get("phase") == "ksweep"]
    cost_recs = load_jsonl(args.cost) if args.cost else []
    cost_map = {
        (r["dataset"], config_name(r)): r
        for r in cost_recs
        if r.get("status") == "ok"
    }

    by_ds = {}
    for rec in final_recs:
        by_ds.setdefault(rec["dataset"], []).append(rec)

    csv_fields = [
        "dataset", "config", "n_runs", "n_ok", "n_fail", "n_attempts",
    ]
    csv_fields += list(STATIC_FIELDS) + list(COST_FIELDS)
    for m in SUMMARY_METRICS:
        csv_fields.extend([f"{m}_mean", f"{m}_std"])
        if m in FINITE_COUNT_METRICS:
            csv_fields.append(f"{m}_n")

    csv_rows = []
    md_lines = ["# KuramotoGNN Study Summary", ""]
    comp_rows = []
    comp_md = ["## Paired Comparisons (95% percentile bootstrap CI)", ""]

    for dataset in sorted(by_ds, key=_dataset_sort_key):
        ds_recs = by_ds[dataset]
        configs = sorted(
            {config_name(r) for r in ds_recs}, key=_config_sort_key
        )
        hom_vals = [
            r.get("homophily")
            for r in ds_recs
            if r.get("homophily") is not None
            and math.isfinite(float(r.get("homophily")))
        ]
        if not hom_vals:
            hom_vals = [
                cost_map[(dataset, c)].get("homophily")
                for c in configs
                if (dataset, c) in cost_map
                and cost_map[(dataset, c)].get("homophily") is not None
            ]
        hom_str = f"{float(hom_vals[0]):.4f}" if hom_vals else "n/a"
        md_lines.append(f"## Dataset: {dataset} (homophily = {hom_str})")
        md_lines.append("")
        md_lines.append(
            "| config | ok/tot | fail | attempts | params (grad) | prop | "
            "test_acc (%) | val_acc (%) | S | R | J | "
            "train_ms | infer_ms | tr_mem_MiB | tr_abs_MiB | "
            "in_mem_MiB | in_abs_MiB |"
        )
        md_lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
            "---:|---:|---:|---:|---:|---:|"
        )

        acc_by_cfg = {}
        extra_rows = []
        for cfg in configs:
            cfg_recs = [r for r in ds_recs if config_name(r) == cfg]
            ok_recs = [r for r in cfg_recs if r.get("status") == "ok"]
            n_runs = len(cfg_recs)
            n_ok = len(ok_recs)
            n_fail = n_runs - n_ok
            n_attempts = sum(int(r.get("attempts", 1)) for r in cfg_recs)
            row = dict(
                dataset=dataset,
                config=cfg,
                n_runs=n_runs,
                n_ok=n_ok,
                n_fail=n_fail,
                n_attempts=n_attempts,
            )

            first_ok = ok_recs[0] if ok_recs else {}
            cost_rec = cost_map.get((dataset, cfg), {})
            for field in STATIC_FIELDS:
                val = first_ok.get(field)
                if val is None:
                    val = cost_rec.get(field)
                row[field] = val
            for field in COST_FIELDS:
                row[field] = cost_rec.get(field)

            stats = {}
            fin_counts = {}
            for m in SUMMARY_METRICS:
                clean = _finite_values([r.get(m) for r in ok_recs])
                mean_v, std_v = _mean_std(clean)
                row[f"{m}_mean"] = mean_v
                row[f"{m}_std"] = std_v
                stats[m] = (mean_v, std_v)
                if m in FINITE_COUNT_METRICS:
                    row[f"{m}_n"] = len(clean)
                    fin_counts[m] = len(clean)
            csv_rows.append(row)

            acc_by_cfg[cfg] = {
                int(r["run"]): float(r["test_acc"])
                for r in ok_recs
                if r.get("test_acc") is not None
            }

            p_tot = row["params_total"]
            p_grad = row["params_with_grad"]
            p_str = (
                f"{p_tot} ({p_grad})"
                if p_tot is not None and p_grad is not None
                else "n/a"
            )
            prop = row["propagations_per_forward"]
            prop_str = str(prop) if prop is not None else "n/a"
            tr_ms = (
                f"{1000.0 * row['train_time_per_epoch']:.2f}"
                if row["train_time_per_epoch"] is not None
                else "n/a"
            )
            in_ms = (
                f"{1000.0 * row['infer_time']:.2f}"
                if row["infer_time"] is not None
                else "n/a"
            )
            s_str = _fmt_metric_n(*stats["S"], fin_counts["S"], n_ok)
            r_str = _fmt_metric_n(*stats["R"], fin_counts["R"], n_ok)
            j_str = _fmt_metric_n(*stats["J"], fin_counts["J"], n_ok)
            md_lines.append(
                f"| {cfg} | {n_ok}/{n_runs} | {n_fail} | {n_attempts} | "
                f"{p_str} | {prop_str} | "
                f"{_fmt_pm(*stats['test_acc'], scale=100.0, fmt='.2f')} | "
                f"{_fmt_pm(*stats['val_acc'], scale=100.0, fmt='.2f')} | "
                f"{s_str} | {r_str} | {j_str} | {tr_ms} | {in_ms} | "
                f"{_fmt_opt(row['train_peak_mem_mib'])} | "
                f"{_fmt_opt(row['train_peak_abs_mib'])} | "
                f"{_fmt_opt(row['infer_peak_mem_mib'])} | "
                f"{_fmt_opt(row['infer_peak_abs_mib'])} |"
            )
            extra_rows.append(
                f"| {cfg} | "
                f"{_fmt_pm(*stats['train_acc'], scale=100.0, fmt='.2f')} | "
                f"{_fmt_pm(*stats['train_loss_eval'], fmt='.4f')} | "
                f"{_fmt_pm(*stats['dirichlet'], fmt='.3f')} | "
                f"{_fmt_pm(*stats['mad'], fmt='.3f')} | "
                f"{_fmt_pm(*stats['zero_rows'], fmt='.3f')} | "
                f"{_fmt_pm(*stats['best_epoch'], fmt='.1f')} | "
                f"{_fmt_pm(*stats['epochs_run'], fmt='.1f')} | "
                f"{_fmt_pm(*stats['wall_time_total'], fmt='.2f')} |"
            )

        md_lines.append("")
        md_lines.append(
            "| config | train_acc (%) | train_loss_eval | dirichlet | "
            "mad | zero_rows | best_epoch | epochs_run | wall_time_total (s) |"
        )
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        md_lines.extend(extra_rows)
        md_lines.append("")

        comp_md.append(f"### {dataset}")
        comp_md.append("")
        comp_md.append(
            "| comparison | pairs | mean diff (pp) | 95% CI (pp) | "
            "wins A / B / tie |"
        )
        comp_md.append("|---|---:|---:|---:|---:|")
        for idx, (cfg_a, cfg_b) in enumerate(_build_comparison_pairs(configs)):
            res = paired_bootstrap(
                acc_by_cfg.get(cfg_a, {}),
                acc_by_cfg.get(cfg_b, {}),
                n_boot=10000,
                seed=idx,
            )
            comp_rows.append(
                dict(dataset=dataset, model_a=cfg_a, model_b=cfg_b, **res)
            )
            diff_pp = (
                f"{100.0 * res['mean_diff']:+.2f}"
                if math.isfinite(res["mean_diff"])
                else "nan"
            )
            ci_pp = (
                f"[{100.0 * res['ci_low']:+.2f}, "
                f"{100.0 * res['ci_high']:+.2f}]"
                if math.isfinite(res["ci_low"])
                else "nan"
            )
            comp_md.append(
                f"| {cfg_a} vs {cfg_b} | {res['n_pairs']} | {diff_pp} | "
                f"{ci_pp} | "
                f"{res['wins_a']} / {res['wins_b']} / {res['ties']} |"
            )
        comp_md.append("")

    summary_csv = osp.join(args.outdir, "summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    comp_csv = osp.join(args.outdir, "comparisons.csv")
    with open(comp_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "model_a",
                "model_b",
                "n_pairs",
                "mean_diff",
                "ci_low",
                "ci_high",
                "wins_a",
                "wins_b",
                "ties",
            ],
        )
        writer.writeheader()
        writer.writerows(comp_rows)

    comp_md_path = osp.join(args.outdir, "comparisons.md")
    with open(comp_md_path, "w") as f:
        f.write("\n".join(comp_md))

    full_md = md_lines + comp_md
    if ksweep_recs:
        full_md += _summarize_ksweep(ksweep_recs, args.outdir)

    summary_md = osp.join(args.outdir, "summary.md")
    with open(summary_md, "w") as f:
        f.write("\n".join(full_md))
    print(f"Wrote summaries to {args.outdir}")


def _aggregate_for_figures(final_recs):
    """Compute (mean, std) per (dataset, config) from successful final runs."""
    grouped = {}
    for rec in final_recs:
        if rec.get("phase") != "final" or rec.get("status") != "ok":
            continue
        ds = rec["dataset"]
        cfg = config_name(rec)
        grouped.setdefault(ds, {}).setdefault(cfg, []).append(rec)

    agg = {}
    for ds, by_cfg in grouped.items():
        agg[ds] = {}
        for cfg, recs in by_cfg.items():
            entry = {}
            for m in ("test_acc", "S", "R", "J"):
                mean_v, std_v = _mean_std([r.get(m) for r in recs])
                if not math.isfinite(std_v):
                    std_v = 0.0
                entry[m] = (mean_v, std_v)
            agg[ds][cfg] = entry
    return agg


def _plot_mlp_band(ax, ds_agg, metric, scale=1.0):
    if "mlp" not in ds_agg:
        return
    mean_v, std_v = ds_agg["mlp"][metric]
    if not math.isfinite(mean_v):
        return
    color, _, label = FAMILY_STYLE["mlp"]
    m_s, s_s = mean_v * scale, std_v * scale
    ax.axhline(m_s, color=color, linestyle="--", linewidth=1.2, label=label)
    ax.axhspan(m_s - s_s, m_s + s_s, color=color, alpha=0.14, linewidth=0)


def _plot_gcn_panel(ax, ds_agg, metric, scale=1.0):
    pts = []
    for cfg, vals in ds_agg.items():
        if cfg.startswith("gcn-"):
            pts.append((int(cfg.split("-")[1]), vals[metric]))
    pts.sort()
    _plot_mlp_band(ax, ds_agg, metric, scale=scale)
    if pts:
        xs = [p[0] for p in pts]
        ys = [p[1][0] * scale for p in pts]
        es = [p[1][1] * scale for p in pts]
        color, marker, label = FAMILY_STYLE["gcn"]
        ax.errorbar(
            xs,
            ys,
            yerr=es,
            color=color,
            marker=marker,
            capsize=3,
            label=label,
        )
        if len(xs) >= 2:
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.minorticks_off()


def _plot_kuramoto_panel(ax, ds_agg, metric, scale=1.0):
    _plot_mlp_band(ax, ds_agg, metric, scale=scale)
    series_specs = [
        ("kuramoto", lambda c: c.startswith("kuramoto-") and "-s" not in c),
        ("kuramoto_s05", lambda c: c.startswith("kuramoto-") and "-s0.5" in c),
        ("k0", lambda c: c.startswith("k0-")),
    ]
    all_ts = set()
    for fam, pred in series_specs:
        pts = []
        for cfg, vals in ds_agg.items():
            if pred(cfg):
                t_val = float(cfg.split("-")[1])
                pts.append((t_val, vals[metric]))
        pts.sort()
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1][0] * scale for p in pts]
        es = [p[1][1] * scale for p in pts]
        all_ts.update(xs)
        color, marker, label = FAMILY_STYLE[fam]
        ax.errorbar(
            xs,
            ys,
            yerr=es,
            color=color,
            marker=marker,
            capsize=3,
            label=label,
        )
    if all_ts:
        ticks = sorted(all_ts)
        if len(ticks) >= 2:
            ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()


def _save_fig(fig, outdir, stem):
    for ext in ("png", "pdf"):
        path = osp.join(outdir, f"{stem}.{ext}")
        fig.savefig(path, dpi=200)


def _figure_a(plt, agg, datasets, outdir):
    nrows = len(datasets)
    fig, axes = plt.subplots(
        nrows, 2, figsize=(8.2, 3.2 * nrows + 0.6), squeeze=False
    )
    for row_idx, ds in enumerate(datasets):
        ax_l, ax_r = axes[row_idx]
        ds_agg = agg[ds]
        _plot_gcn_panel(ax_l, ds_agg, "test_acc", scale=100.0)
        _plot_kuramoto_panel(ax_r, ds_agg, "test_acc", scale=100.0)
        lo = min(ax_l.get_ylim()[0], ax_r.get_ylim()[0])
        hi = max(ax_l.get_ylim()[1], ax_r.get_ylim()[1])
        ax_l.set_ylim(lo, hi)
        ax_r.set_ylim(lo, hi)
        ax_l.set_ylabel("Test accuracy (%)")
        ax_l.set_title(f"{ds}: GCN vs. layers L")
        ax_r.set_title(f"{ds}: KuramotoGNN / K0 vs. time T")
        ax_l.set_xlabel("Layers L (= propagations)")
        ax_r.set_xlabel("Integration time T (prop. = 4T / step)")

    handles, labels = [], []
    for ax in axes.ravel():
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl not in labels:
                handles.append(h)
                labels.append(lbl)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(5, len(labels)),
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save_fig(fig, outdir, "figure_a")
    plt.close(fig)


def _figure_b(plt, agg, datasets, outdir):
    metrics = [
        ("S", "Relative spread S"),
        ("R", "Normalized Dirichlet R"),
        ("J", "Fisher ratio J"),
    ]
    ncols = 2 * len(datasets)
    fig, axes = plt.subplots(
        3, ncols, figsize=(3.9 * ncols, 8.6), squeeze=False
    )
    for ds_idx, ds in enumerate(datasets):
        ds_agg = agg[ds]
        c_l, c_r = 2 * ds_idx, 2 * ds_idx + 1
        for m_idx, (m_key, m_label) in enumerate(metrics):
            ax_l = axes[m_idx, c_l]
            ax_r = axes[m_idx, c_r]
            _plot_gcn_panel(ax_l, ds_agg, m_key)
            _plot_kuramoto_panel(ax_r, ds_agg, m_key)
            lo = min(ax_l.get_ylim()[0], ax_r.get_ylim()[0])
            hi = max(ax_l.get_ylim()[1], ax_r.get_ylim()[1])
            ax_l.set_ylim(lo, hi)
            ax_r.set_ylim(lo, hi)
            if ds_idx == 0:
                ax_l.set_ylabel(m_label)
            if m_idx == 0:
                ax_l.set_title(f"{ds}: GCN (L)")
                ax_r.set_title(f"{ds}: Kuramoto / K0 (T)")
            if m_idx == 2:
                ax_l.set_xlabel("Layers L")
                ax_r.set_xlabel("Time T")

    handles, labels = [], []
    for ax in axes.ravel():
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl not in labels:
                handles.append(h)
                labels.append(lbl)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(5, len(labels)),
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save_fig(fig, outdir, "figure_b")
    plt.close(fig)


def _family_and_tag(cfg):
    if cfg == "mlp":
        return "mlp", "MLP"
    if cfg.startswith("gcn-"):
        return "gcn", f"L={cfg.split('-')[1]}"
    if cfg.startswith("k0-"):
        return "k0", f"K0-{cfg.split('-')[1]}"
    if cfg.endswith("-s0.5"):
        return "kuramoto_s05", f"T={cfg.split('-')[1]}*"
    return "kuramoto", f"T={cfg.split('-')[1]}"


def _pareto_front(points):
    """Return Pareto-optimal points maximizing y while minimizing x."""
    ordered = sorted(points, key=lambda p: (p[0], -p[1]))
    front = []
    best_y = -float("inf")
    for x, y in ordered:
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front


def _format_log_xaxis(ax):
    """Label only major log ticks with plain numbers to avoid overlap."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.set_xscale("log")
    lo_x, hi_x = ax.get_xlim()
    decades = [
        10 ** k
        for k in range(-12, 13)
        if lo_x <= 10 ** k <= hi_x
    ]
    if len(decades) >= 2:
        subs = (1.0,)
    else:
        ticks_125 = [
            m * (10 ** k)
            for k in range(-12, 13)
            for m in (1.0, 2.0, 5.0)
            if lo_x <= m * (10 ** k) <= hi_x
        ]
        subs = (
            (1.0, 2.0, 5.0)
            if len(ticks_125) >= 2
            else (1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 7.0)
        )
    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=subs))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _merge_cost_points(entries):
    """Merge points with nearly identical cost and accuracy for labeling."""
    groups = []
    for entry in entries:
        x_val, y_val = entry[1], entry[2]
        placed = False
        for grp in groups:
            gx, gy = grp[0][1], grp[0][2]
            same_x = (
                x_val > 0
                and gx > 0
                and abs(math.log10(x_val) - math.log10(gx)) < 0.03
            )
            if same_x and abs(y_val - gy) < 3.0:
                grp.append(entry)
                placed = True
                break
        if not placed:
            groups.append([entry])
    merged = []
    for grp in groups:
        grp.sort(key=lambda e: (e[4].endswith("*"), _config_sort_key(e[0])))
        tags = []
        for entry in grp:
            if entry[4] not in tags:
                tags.append(entry[4])
        mx = math.exp(sum(math.log(e[1]) for e in grp) / len(grp))
        my = sum(e[2] for e in grp) / len(grp)
        merr = max(e[3] for e in grp)
        cfgs = tuple(e[0] for e in grp)
        merged.append((cfgs, mx, my, merr, ", ".join(tags)))
    return merged


def _annotate_cost_panel(ax, ds, entries):
    """Place non-overlapping labels on a cost panel, merging ties."""
    merged = _merge_cost_points(entries)
    kura_idx = 0
    for cfgs, x_val, y_val, err_val, label_txt in merged:
        is_kura = any(c.startswith("kuramoto-") for c in cfgs)
        if is_kura:
            above = (kura_idx % 2) == 1
            kura_idx += 1
            anchor_y = y_val + err_val if above else y_val - err_val
            dy = 3 if above else -3
            va = "bottom" if above else "top"
            is_last = "kuramoto-32-s0.5" in cfgs
            ha = "right" if is_last else "center"
            dx = -2 if is_last else 0
            ax.annotate(
                label_txt,
                (x_val, anchor_y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=7,
                color=TEXT_SECONDARY,
            )
        elif cfgs == ("gcn-8",) and ds == "actor":
            ax.annotate(
                label_txt,
                (x_val, y_val - err_val),
                xytext=(0, -3),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=7,
                color=TEXT_SECONDARY,
            )
        elif cfgs == ("gcn-4",) and ds == "cora":
            ax.annotate(
                label_txt,
                (x_val, y_val),
                xytext=(5, -2),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=7,
                color=TEXT_SECONDARY,
            )
        elif cfgs == ("gcn-8",) and ds == "cora":
            ax.annotate(
                label_txt,
                (x_val, y_val),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7,
                color=TEXT_SECONDARY,
            )
        elif cfgs == ("mlp",) and ds == "cora":
            ax.annotate(
                label_txt,
                (x_val, y_val),
                xytext=(6, -2),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=7,
                color=TEXT_SECONDARY,
            )
        else:
            ax.annotate(
                label_txt,
                (x_val, y_val),
                xytext=(4, 2),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=7,
                color=TEXT_SECONDARY,
            )


def _figure_c(plt, agg, cost_recs, datasets, outdir):
    cost_map = {
        (r["dataset"], config_name(r)): r
        for r in cost_recs
        if r.get("status") == "ok"
    }
    cost_specs = [
        ("train_time_per_epoch", "Train time / epoch (ms)", 1000.0),
        ("infer_time", "Inference time (ms)", 1000.0),
        ("train_peak_abs_mib", "Total peak train memory (MiB)", 1.0),
    ]
    nrows = len(datasets)
    fig, axes = plt.subplots(
        nrows, 3, figsize=(11.0, 3.4 * nrows + 0.8), squeeze=False
    )
    for r_idx, ds in enumerate(datasets):
        ds_agg = agg[ds]
        for c_idx, (c_key, x_label, x_scale) in enumerate(cost_specs):
            ax = axes[r_idx, c_idx]
            pts = []
            entries = []
            for cfg in sorted(ds_agg, key=_config_sort_key):
                if cfg.startswith("k0-"):
                    continue
                metrics_dict = ds_agg[cfg]
                crec = cost_map.get((ds, cfg))
                if crec is None or crec.get(c_key) is None:
                    continue
                x_val = float(crec[c_key]) * x_scale
                y_mean, y_std = metrics_dict["test_acc"]
                if not (math.isfinite(x_val) and math.isfinite(y_mean)):
                    continue
                y_mean_pp = y_mean * 100.0
                y_std_pp = y_std * 100.0
                fam, tag = _family_and_tag(cfg)
                color, marker, label = FAMILY_STYLE[fam]
                if fam == "kuramoto_s05":
                    label = "KuramotoGNN (* = step 0.5)"
                ax.errorbar(
                    [x_val],
                    [y_mean_pp],
                    yerr=[y_std_pp],
                    color=color,
                    marker=marker,
                    linestyle="none",
                    capsize=2.5,
                    label=label,
                )
                entries.append((cfg, x_val, y_mean_pp, y_std_pp, tag))
                pts.append((x_val, y_mean_pp))

            if not pts:
                ax.text(
                    0.5,
                    0.5,
                    "N/A on CPU",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color=TEXT_SECONDARY,
                )
                ax.set_xticks([])
            else:
                _annotate_cost_panel(ax, ds, entries)
                front = _pareto_front(pts)
                if front:
                    fx = [p[0] for p in front]
                    fy = [p[1] for p in front]
                    ax.plot(
                        fx,
                        fy,
                        color=TEXT,
                        linestyle="--",
                        linewidth=1.1,
                        marker="o",
                        markersize=8,
                        markerfacecolor="none",
                        markeredgecolor=TEXT,
                        markeredgewidth=1.0,
                        label="Pareto front",
                    )
                ax.margins(x=0.08, y=0.14)
                if all(p[0] > 0 for p in pts):
                    _format_log_xaxis(ax)
            ax.set_xlabel(x_label)
            if c_idx == 0:
                ax.set_ylabel("Test accuracy (%)")
            ax.set_title(f"{ds}: {x_label.split(' (')[0]}")

    handles, labels = [], []
    for ax in axes.ravel():
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl not in labels:
                handles.append(h)
                labels.append(lbl)
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=min(6, len(labels)),
            bbox_to_anchor=(0.5, 0.99),
        )
    fig.text(
        0.5,
        0.01,
        "Note: K0 configurations are excluded because their measured cost "
        "includes the coupling term (computed and multiplied by zero).",
        ha="center",
        va="bottom",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    _save_fig(fig, outdir, "figure_c")
    plt.close(fig)


def cmd_figures(args):
    """Generate Figures A, B, and C in PNG and PDF formats."""
    os.makedirs(args.outdir, exist_ok=True)
    raw_final = dedupe_runs(load_jsonl(args.final))
    final_recs = [r for r in raw_final if r.get("phase") == "final"]
    _validate_final_groups(final_recs)
    agg = _aggregate_for_figures(final_recs)
    datasets = sorted(agg, key=_dataset_sort_key)
    if not datasets:
        raise ValueError("No successful final records found for plotting.")

    plt = setup()
    _figure_a(plt, agg, datasets, args.outdir)
    _figure_b(plt, agg, datasets, args.outdir)
    if args.cost:
        cost_recs = load_jsonl(args.cost)
        _figure_c(plt, agg, cost_recs, datasets, args.outdir)
    print(f"Wrote figures to {args.outdir}")


def build_parser():
    """Construct the report CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Reporting CLI for the KuramotoGNN study."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sel = sub.add_parser(
        "select", help="Select best hyperparameters from tuning runs."
    )
    p_sel.add_argument("--tune", nargs="+", required=True)
    p_sel.add_argument("--out", required=True)
    p_sel.add_argument(
        "--allow_incomplete",
        action="store_true",
        help="Write output even if tuning runs are missing.",
    )

    p_sum = sub.add_parser(
        "summarize", help="Write summary tables, CIs, and K-sweep check."
    )
    p_sum.add_argument("--final", nargs="+", required=True)
    p_sum.add_argument("--cost", nargs="+", default=None)
    p_sum.add_argument("--ksweep", nargs="+", default=None)
    p_sum.add_argument("--outdir", required=True)

    p_fig = sub.add_parser(
        "figures", help="Generate Figures A, B, and C as PNG and PDF."
    )
    p_fig.add_argument("--final", nargs="+", required=True)
    p_fig.add_argument("--cost", nargs="+", default=None)
    p_fig.add_argument("--outdir", required=True)

    return parser


def main():
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "select":
        cmd_select(args)
    elif args.command == "summarize":
        cmd_summarize(args)
    elif args.command == "figures":
        cmd_figures(args)


if __name__ == "__main__":
    main()
