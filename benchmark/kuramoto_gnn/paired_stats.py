"""Paired statistical comparisons and TOST equivalence tests on experiment
results.

Reads per-run test accuracies from JSON lists (as written by
``other_datasets.py --out``), JSONL files (as written by ``ablation.py``),
log files containing JSON records per line, and ``compare_official.py`` logs,
and computes paired comparisons (paired t-test, exact Wilcoxon signed-rank
test, 95% t confidence interval, win/loss/tie counts, and TOST equivalence
test) as well as comparisons against fixed paper-reported means.

Usage:
    python benchmark/kuramoto_gnn/paired_stats.py --preset webkb
    python benchmark/kuramoto_gnn/paired_stats.py --preset cora_official
    python benchmark/kuramoto_gnn/paired_stats.py --preset ablation
    python benchmark/kuramoto_gnn/paired_stats.py --preset heldout
    python benchmark/kuramoto_gnn/paired_stats.py --preset files \\
        --a results/new_texas.json:kuramoto \\
        --b results/new_texas.json:mlp --margin 2
"""
import argparse
import glob
import gzip
import json
import math
import os
import os.path as osp
import re

import numpy as np
from scipy import stats

HERE = osp.dirname(osp.abspath(__file__))
DEFAULT_RESULTS_DIR = osp.join(HERE, 'results')
DEFAULT_HELDOUT_JSON = osp.join(
    DEFAULT_RESULTS_DIR,
    'sherlock_Q',
    'results',
    'heldout2',
    'trajectory_prediction.json.gz',
)

EQUIVALENCE_NOTE = (
    'Note: A non-significant difference (large paired t / Wilcoxon p) is '
    'NOT evidence of equivalence. Equivalence at alpha = 0.05 is claimed '
    'only when TOST rejects both one-sided null hypotheses (TOST p < 0.05).'
)
REPORTED_NOTE = (
    'Note: Comparison against a reported number treats the paper mean as a '
    'fixed reference value; the paper\'s own split-to-split spread and '
    'number of runs are not taken into account, and the paper\'s runs used '
    'different splits/seeds.'
)
HELDOUT_NOTE = (
    'Note: The TOST margins are conventions chosen for this report '
    '(default +/-0.01 in 1 - cos for trajectory errors and +/-1.0 pp for '
    'percent parameter errors). The clean-start rows isolate the parameter '
    'error, whereas the noisy-start rows mostly measure the noise in the '
    'initial phases (the oracle has no parameter error there).'
)

COMPARE_HEADER_RE = re.compile(
    r'^(\S+):\s+\d+\s+nodes.*?T=([\d.]+),\s+K=([\d.]+)')
COMPARE_RUN_RE = re.compile(
    r'^Run\s+(\d+)\s+\(split seed\s*(\d+)\):\s+(.+)$')
COMPARE_MODEL_RE = re.compile(
    r'(official|PyG \(official options\)|PyG \(paper equation\))'
    r'\s+([\d.]+)\s+\(\d+s\)')

WEBKB_DATASETS = ('texas', 'wisconsin', 'cornell')
WEBKB_PAPER_TABLE8 = {
    'texas': 85.4,
    'wisconsin': 87.6,
    'cornell': 77.49,
}
WEBKB_PAIRS = (
    ('kuramoto', 'mlp'),
    ('kuramoto_official', 'mlp'),
    ('kuramoto', 'kuramoto_omega0'),
    ('kuramoto_official', 'kuramoto'),
    ('gcn', 'mlp'),
)

ABLATION_COMPARISONS = (
    ('paper+mean_field', '+ mean-field coupling', -0.15),
    ('paper+normalization', '+ squareplus', -0.05),
    ('paper+clamp', '+ clamped X(0)', -0.14),
    ('paper+detach_omega', '+ detached Omega', 0.38),
    ('paper+normalize_over', '+ normalization over sources', -4.54),
    ('official-mean_field', 'Official options, exact coupling', -2.69),
    ('official', 'Official options (README.md)', -1.08),
)


def _json_loads_dict(line):
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def load_records(paths):
    """Collects per-run dict records from JSON, JSONL, and text log files."""
    if isinstance(paths, str):
        paths = [paths]
    records = []
    for path in paths:
        with open(path) as f:
            text = f.read()
        stripped = text.lstrip()
        if stripped.startswith('['):
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, list):
                records.extend(r for r in data if isinstance(r, dict))
                continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line.startswith('{'):
                continue
            obj = _json_loads_dict(line)
            if obj is not None:
                records.append(obj)
    return records


def load_compare_official_logs(paths):
    """Parses ``compare_official.py`` stdout log files into run records."""
    if isinstance(paths, str):
        paths = [paths]
    records = []
    for path in paths:
        dataset = 'Cora'
        time_t = None
        coupling = None
        with open(path) as f:
            for raw_line in f:
                line = raw_line.strip()
                header_match = COMPARE_HEADER_RE.match(line)
                if header_match is not None:
                    dataset = header_match.group(1)
                    time_t = float(header_match.group(2))
                    coupling = float(header_match.group(3))
                    continue
                run_match = COMPARE_RUN_RE.match(line)
                if run_match is None:
                    continue
                run = int(run_match.group(1))
                split_seed = int(run_match.group(2))
                rest = run_match.group(3)
                for model_match in COMPARE_MODEL_RE.finditer(rest):
                    records.append(
                        dict(
                            dataset=dataset,
                            model=model_match.group(1),
                            run=run,
                            split_seed=split_seed,
                            test=float(model_match.group(2)),
                            time=time_t,
                            coupling=coupling,
                        ))
    return records


def load_ablation_results(results_dir):
    """Loads ablation JSONLs (jobs A, B) and ``PyG (official options)``."""
    jsonl_paths = [
        osp.join(results_dir, 'sherlock_A', 'results', 'ablation',
                 'fast.jsonl'),
        osp.join(results_dir, 'sherlock_B', 'results', 'ablation',
                 'official-mean_field.jsonl'),
        osp.join(results_dir, 'sherlock_B', 'results', 'ablation',
                 'paper+normalize_over.jsonl'),
    ]
    existing_jsonls = [p for p in jsonl_paths if osp.exists(p)]
    records = load_records(existing_jsonls)
    for rec in records:
        rec.setdefault('dataset', 'Cora')

    log_paths = sorted(glob.glob(osp.join(results_dir, 'run*.log')))
    if log_paths:
        for rec in load_compare_official_logs(log_paths):
            if rec['model'] == 'PyG (official options)':
                rec['config'] = 'official'
                rec['model'] = 'official'
                records.append(rec)
    return records


def _pairing_field(group):
    if any('run' in r for r in group):
        return 'run'
    if all('split' in r for r in group):
        splits = {r['split'] for r in group}
        seeds = {r['seed'] for r in group if 'seed' in r}
        if len(splits) <= 1 and len(seeds) > 1:
            return 'seed'
        return 'split'
    if any('split' in r for r in group):
        return 'split'
    return 'seed'


def index_records(records, default_dataset=''):
    """Keys records by ``(dataset, model_or_config, split_or_seed)`` in %."""
    grouped = {}
    for rec in records:
        if 'error' in rec or 'test' not in rec:
            continue
        dataset = str(rec.get('dataset', default_dataset))
        model = rec.get('model')
        if model is None:
            model = rec.get('config', '')
        model = str(model)
        grouped.setdefault((dataset, model), []).append(rec)

    indexed = {}
    for (dataset, model), group in grouped.items():
        field = _pairing_field(group)
        for rec in group:
            if field not in rec:
                continue
            indexed[(dataset, model, rec[field])] = 100.0 * float(rec['test'])
    return indexed


def extract_series(indexed, dataset, model):
    """Extracts ``{split_or_seed: accuracy_pct}`` for ``(dataset, model)``."""
    return {
        unit: val
        for (ds, mdl, unit), val in indexed.items()
        if ds == dataset and mdl == model
    }


def paired_comparison(label, scores_a, scores_b, margin, alpha=0.05,
                      dataset='', model_a='', model_b=''):
    """Computes paired t, exact Wilcoxon, CI, win/loss/tie, and TOST stats."""
    common = sorted(set(scores_a) & set(scores_b))
    n = len(common)
    if n < 2:
        raise ValueError(
            f"Comparison '{label}' needs at least 2 paired splits, got {n}")
    if margin <= 0:
        raise ValueError(f'TOST margin must be positive, got {margin}')

    vals_a = np.array([scores_a[k] for k in common], dtype=float)
    vals_b = np.array([scores_b[k] for k in common], dtype=float)
    diffs = vals_a - vals_b

    mean_a = float(np.mean(vals_a))
    std_a = float(np.std(vals_a, ddof=1))
    mean_b = float(np.mean(vals_b))
    std_b = float(np.std(vals_b, ddof=1))
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    se_diff = std_diff / math.sqrt(n)
    df = n - 1

    t_crit = float(stats.t.ppf(0.975, df=df))
    ci_low = mean_diff - t_crit * se_diff
    ci_high = mean_diff + t_crit * se_diff

    if se_diff == 0.0:
        t_stat = (0.0 if mean_diff == 0.0
                  else float(np.sign(mean_diff) * np.inf))
        paired_t_p = 1.0 if mean_diff == 0.0 else 0.0
        p_lower = 0.0 if mean_diff > -margin else 1.0
        p_upper = 0.0 if mean_diff < margin else 1.0
    else:
        t_res = stats.ttest_rel(vals_a, vals_b)
        t_stat = float(t_res.statistic)
        paired_t_p = float(t_res.pvalue)
        t_lower = (mean_diff + margin) / se_diff
        t_upper = (mean_diff - margin) / se_diff
        p_lower = float(stats.t.sf(t_lower, df=df))
        p_upper = float(stats.t.cdf(t_upper, df=df))

    tost_p = max(p_lower, p_upper)
    equivalent = tost_p < alpha

    if np.all(diffs == 0):
        wilcoxon_stat = float('nan')
        wilcoxon_p = float('nan')
        wilcoxon_note = 'all differences are zero; exact Wilcoxon p is NaN'
    else:
        w_res = stats.wilcoxon(diffs, method='exact')
        wilcoxon_stat = float(w_res.statistic)
        wilcoxon_p = float(w_res.pvalue)
        wilcoxon_note = None

    return dict(
        label=label,
        dataset=dataset,
        model_a=model_a,
        model_b=model_b,
        n=n,
        keys=common,
        values_a=vals_a.tolist(),
        values_b=vals_b.tolist(),
        diffs=diffs.tolist(),
        mean_a=mean_a,
        std_a=std_a,
        mean_b=mean_b,
        std_b=std_b,
        mean_diff=mean_diff,
        std_diff=std_diff,
        se_diff=se_diff,
        ci95_low=ci_low,
        ci95_high=ci_high,
        t_stat=t_stat,
        paired_t_p=paired_t_p,
        wilcoxon_stat=wilcoxon_stat,
        wilcoxon_p=wilcoxon_p,
        wilcoxon_note=wilcoxon_note,
        better=int(np.sum(diffs > 0)),
        worse=int(np.sum(diffs < 0)),
        equal=int(np.sum(diffs == 0)),
        tost_margin=float(margin),
        tost_p_lower=p_lower,
        tost_p_upper=p_upper,
        tost_p=tost_p,
        equivalent=bool(equivalent),
    )


def compare_with_reported(label, scores, reported_mean, dataset='', model=''):
    """Compares one configuration's splits against a fixed reported mean."""
    keys = sorted(scores)
    n = len(keys)
    if n < 2:
        raise ValueError(
            f"Comparison '{label}' needs at least 2 splits, got {n}")
    vals = np.array([scores[k] for k in keys], dtype=float)
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    diff = mean - float(reported_mean)
    gap_se = diff / se if se > 0.0 else float('nan')
    return dict(
        label=label,
        dataset=dataset,
        model=model,
        n=n,
        keys=keys,
        values=vals.tolist(),
        mean=mean,
        std=std,
        se=se,
        ci95_low=mean - t_crit * se,
        ci95_high=mean + t_crit * se,
        reported_mean=float(reported_mean),
        diff=diff,
        gap_se=gap_se,
    )


def _fmt_p(val):
    if math.isnan(val):
        return 'NaN'
    if val < 1e-4:
        return f'{val:.2e}'
    return f'{val:.4f}'


def format_paired_table(results, digits=2, lower_is_better=False):
    """Formats paired comparison results as a Markdown table."""
    count_header = (
        'A lower/A higher/equal' if lower_is_better else 'better/worse/equal')
    headers = [
        'comparison',
        'n',
        'mean A',
        'mean B',
        'diff [95% CI]',
        'paired t p',
        'Wilcoxon p',
        count_header,
        'TOST margin and p',
        'equivalent?',
    ]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    notes = []
    for r in results:
        diff_str = (
            f"{r['mean_diff']:+.{digits}f} "
            f"[{r['ci95_low']:+.{digits}f}, {r['ci95_high']:+.{digits}f}]")
        w_str = _fmt_p(r['wilcoxon_p'])
        if r['wilcoxon_note']:
            w_str = f'{w_str}*'
            notes.append(f"\\* {r['label']}: {r['wilcoxon_note']}.")
        if lower_is_better:
            bwe = f"{r['worse']}/{r['better']}/{r['equal']}"
        else:
            bwe = f"{r['better']}/{r['worse']}/{r['equal']}"
        tost_str = f"+/-{r['tost_margin']:g}: p={_fmt_p(r['tost_p'])}"
        eq_str = 'yes' if r['equivalent'] else 'no'
        row = [
            r['label'],
            str(r['n']),
            f"{r['mean_a']:.{digits}f}",
            f"{r['mean_b']:.{digits}f}",
            diff_str,
            _fmt_p(r['paired_t_p']),
            w_str,
            bwe,
            tost_str,
            eq_str,
        ]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.append('')
    lines.append(EQUIVALENCE_NOTE)
    lines.extend(notes)
    return '\n'.join(lines)


def format_reported_table(results):
    """Formats comparisons against reported means as a Markdown table."""
    headers = [
        'comparison',
        'n',
        'mean +/- SE',
        '95% t CI',
        'reported',
        'diff (ours - rep)',
        'gap (SE)',
    ]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    for r in results:
        ci_str = f"[{r['ci95_low']:.2f}, {r['ci95_high']:.2f}]"
        gap_str = 'NaN' if math.isnan(r['gap_se']) else f"{r['gap_se']:+.2f}"
        row = [
            r['label'],
            str(r['n']),
            f"{r['mean']:.2f} +/- {r['se']:.2f}",
            ci_str,
            f"{r['reported_mean']:.2f}",
            f"{r['diff']:+.2f}",
            gap_str,
        ]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.append('')
    lines.append(REPORTED_NOTE)
    return '\n'.join(lines)


def run_webkb(results_dir, margin, alpha):
    """Runs the ``webkb`` preset over Texas, Wisconsin, and Cornell."""
    paired, reported, skipped = [], [], []
    for ds in WEBKB_DATASETS:
        log_path = osp.join(results_dir, 'sherlock_J', f'webkb_{ds}.log')
        if not osp.exists(log_path):
            skipped.append(f'Missing file: {log_path}')
            continue
        indexed = index_records(load_records(log_path))
        ds_title = ds.capitalize()
        for model_a, model_b in WEBKB_PAIRS:
            sa = extract_series(indexed, ds, model_a)
            sb = extract_series(indexed, ds, model_b)
            label = f'{ds_title}: {model_a} vs {model_b}'
            paired.append(
                paired_comparison(label, sa, sb, margin, alpha=alpha,
                                  dataset=ds, model_a=model_a,
                                  model_b=model_b))
        rep_val = WEBKB_PAPER_TABLE8[ds]
        for model in ('kuramoto_official', 'kuramoto'):
            scores = extract_series(indexed, ds, model)
            label = f'{ds_title}: {model} vs Table 8'
            reported.append(
                compare_with_reported(label, scores, rep_val, dataset=ds,
                                      model=model))
    return dict(paired=paired, reported=reported, skipped=skipped, extra=[])


def run_cora_official(results_dir, margin, alpha):
    """Runs the ``cora_official`` preset (T=12 K=1 and T=8 K=0.9)."""
    paired, reported, skipped = [], [], []

    t12_paths = sorted(
        glob.glob(osp.join(results_dir, 'sherlock_J',
                           'paper_setting_run*.log')))
    if t12_paths:
        idx12 = index_records(load_compare_official_logs(t12_paths))
        sa = extract_series(idx12, 'Cora', 'official')
        sb = extract_series(idx12, 'Cora', 'PyG (paper equation)')
        if set(sa) & set(sb):
            paired.append(
                paired_comparison(
                    'Cora T=12, K=1: official vs PyG (paper equation)',
                    sa, sb, margin, alpha=alpha, dataset='Cora',
                    model_a='official', model_b='PyG (paper equation)'))
        else:
            skipped.append(
                'No paired runs in paper_setting_run*.log for T=12, K=1.')
        if sa:
            reported.append(
                compare_with_reported(
                    'Cora T=12, K=1: official vs paper (85.18)',
                    sa, 85.18, dataset='Cora', model='official'))
    else:
        skipped.append('Missing paper_setting_run*.log under sherlock_J.')

    t8_paths = sorted(glob.glob(osp.join(results_dir, 'run*.log')))
    if t8_paths:
        idx8 = index_records(load_compare_official_logs(t8_paths))
        sa8 = extract_series(idx8, 'Cora', 'official')
        sb8 = extract_series(idx8, 'Cora', 'PyG (official options)')
        if set(sa8) & set(sb8):
            paired.append(
                paired_comparison(
                    'Cora T=8, K=0.9: official vs PyG (official options)',
                    sa8, sb8, margin, alpha=alpha, dataset='Cora',
                    model_a='official', model_b='PyG (official options)'))
        else:
            skipped.append(
                'No paired runs in results/run*.log for T=8, K=0.9.')
    else:
        skipped.append(
            'Missing per-split T=8, K=0.9 logs (results/run*.log); '
            'skipped official vs PyG (official options).')

    return dict(paired=paired, reported=reported, skipped=skipped, extra=[])


def run_ablation(results_dir, margin, alpha):
    """Runs the ``ablation`` preset and checks EXPERIMENTS.md deltas."""
    records = load_ablation_results(results_dir)
    indexed = index_records(records, default_dataset='Cora')
    paper = extract_series(indexed, 'Cora', 'paper')
    paired, skipped, mismatches = [], [], []
    if not paper:
        skipped.append('Missing paper baseline in ablation results.')
        return dict(paired=[], reported=[], skipped=skipped, extra=[])

    for key, desc, expected_delta in ABLATION_COMPARISONS:
        sa = extract_series(indexed, 'Cora', key)
        if not (set(sa) & set(paper)):
            skipped.append(f"Missing ablation series '{key}'.")
            continue
        res = paired_comparison(
            f'{desc} vs Paper equation',
            sa, paper, margin, alpha=alpha, dataset='Cora',
            model_a=key, model_b='paper')
        res['expected_delta'] = expected_delta
        paired.append(res)
        actual = round(res['mean_diff'], 2)
        if abs(actual - expected_delta) > 1e-9:
            mismatches.append(
                f"{desc}: computed {actual:+.2f} != expected "
                f"{expected_delta:+.2f}")

    if mismatches:
        extra = ['EXPERIMENTS.md Delta mismatches: ' + '; '.join(mismatches)]
    else:
        expected_str = ', '.join(
            f'{d:+.2f}' for _, _, d in ABLATION_COMPARISONS)
        extra = [
            f'EXPERIMENTS.md Delta check: all {len(paired)} configurations '
            f'match ({expected_str}).'
        ]
    return dict(paired=paired, reported=[], skipped=skipped, extra=extra)


def load_heldout_data(path):
    """Loads ``trajectory_prediction.py`` JSON or gzipped JSON output."""
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def _extract_heldout_series(records, method, metric, clean=False, scale=1.0,
                            graph=None):
    series = {}
    for rec in records:
        if graph is not None and rec.get('graph') != graph:
            continue
        mdata = rec.get('methods', {}).get(method)
        if not isinstance(mdata, dict):
            continue
        source = mdata.get('clean_start') if clean else mdata
        if not isinstance(source, dict):
            continue
        val = source.get(metric)
        if val is None:
            continue
        key = (rec['seed'] if graph is not None
               else (rec['graph'], rec['seed']))
        series[key] = float(val) * scale
    return series


def _append_heldout_pair(paired, skipped, task_rows, label, records, model_a,
                         model_b, metric, row_margin, alpha, task, clean=False,
                         scale=1.0, graph=None):
    sa = _extract_heldout_series(
        records, model_a, metric, clean=clean, scale=scale, graph=graph)
    sb = _extract_heldout_series(
        records, model_b, metric, clean=clean, scale=scale, graph=graph)
    ds = f'{task}:{graph}' if graph is not None else task
    try:
        res = paired_comparison(
            label, sa, sb, row_margin, alpha=alpha, dataset=ds,
            model_a=model_a, model_b=model_b)
    except ValueError as exc:
        skipped.append(f'{label} ({exc})')
        return
    paired.append(res)
    task_rows.append(res)


def run_heldout(heldout_json, margin, alpha, param_margin=1.0):
    """Runs the ``heldout`` preset on ``trajectory_prediction.py`` output."""
    data = load_heldout_data(heldout_json)
    config = data.get('config', {})
    records = data.get('records', [])
    tasks = config.get('tasks') or sorted({r['task'] for r in records})
    noises = config.get('noise') or sorted({r['noise'] for r in records})
    graphs = config.get('graphs') or sorted({r['graph'] for r in records})

    by_task_noise = {}
    for rec in records:
        key = (rec['task'], float(rec['noise']))
        by_task_noise.setdefault(key, []).append(rec)

    paired, skipped, task_tables = [], [], []
    for task in tasks:
        task_rows = []
        for noise in noises:
            subset = by_task_noise.get((task, float(noise)), [])
            s = f'{noise:g}'

            # a. Clean-start extrapolation error (pooled + per graph).
            _append_heldout_pair(
                paired, skipped, task_rows,
                f'{task} s={s} clean extrap: gradient - regression (pooled)',
                subset, 'gradient', 'regression', 'extrap_error', margin,
                alpha, task, clean=True)
            for graph in graphs:
                _append_heldout_pair(
                    paired, skipped, task_rows,
                    f'{task} s={s} clean extrap: '
                    f'gradient - regression ({graph})',
                    subset, 'gradient', 'regression', 'extrap_error', margin,
                    alpha, task, clean=True, graph=graph)

            # b. Clean-start interpolation error (pooled only).
            _append_heldout_pair(
                paired, skipped, task_rows,
                f'{task} s={s} clean interp: gradient - regression (pooled)',
                subset, 'gradient', 'regression', 'interp_error', margin,
                alpha, task, clean=True)

            # c. Parameter recovery errors as percent (pooled only).
            if task == 'global':
                _append_heldout_pair(
                    paired, skipped, task_rows,
                    f'{task} s={s} K error %: gradient - regression',
                    subset, 'gradient', 'regression', 'k_rel_error',
                    param_margin, alpha, task, scale=100.0)
            elif task == 'edges':
                _append_heldout_pair(
                    paired, skipped, task_rows,
                    f'{task} s={s} W error %: gradient - regression',
                    subset, 'gradient', 'regression', 'w_rel_l2',
                    param_margin, alpha, task, scale=100.0)
            _append_heldout_pair(
                paired, skipped, task_rows,
                f'{task} s={s} omega error %: gradient - regression',
                subset, 'gradient', 'regression', 'omega_rel_l2',
                param_margin, alpha, task, scale=100.0)

            # d. Noisy-start extrapolation error vs oracle (pooled only).
            for model_a in ('gradient', 'regression'):
                _append_heldout_pair(
                    paired, skipped, task_rows,
                    f'{task} s={s} noisy extrap: '
                    f'{model_a} - oracle (pooled)',
                    subset, model_a, 'oracle', 'extrap_error', margin,
                    alpha, task)

        task_tables.append((task, task_rows))

    return dict(
        paired=paired,
        reported=[],
        skipped=skipped,
        extra=[HELDOUT_NOTE],
        task_tables=task_tables,
    )


def _parse_model_spec(spec, has_files):
    if ':' in spec:
        path, model = spec.rsplit(':', 1)
        return path, model
    if has_files:
        return '', spec
    raise ValueError(
        f"Expected FILE:MODEL (or MODEL when --files is given), got '{spec}'")


def run_files(args, margin, alpha):
    """Runs the generic ``files`` preset for user-specified files/models."""
    if not args.a or not args.b:
        raise ValueError("'--preset files' requires both '--a' and '--b'")
    extra_files = args.files or []
    path_a, model_a = _parse_model_spec(args.a, bool(extra_files))
    path_b, model_b = _parse_model_spec(args.b, bool(extra_files))

    files_a = list(dict.fromkeys(([path_a] if path_a else []) + extra_files))
    files_b = list(dict.fromkeys(([path_b] if path_b else []) + extra_files))
    if not files_a or not files_b:
        raise ValueError('No input files specified for --a or --b')

    idx_a = index_records(load_records(files_a))
    idx_b = index_records(load_records(files_b))

    datasets_a = {ds for ds, mdl, _ in idx_a if mdl == model_a}
    datasets_b = {ds for ds, mdl, _ in idx_b if mdl == model_b}

    if args.dataset is not None:
        ds_pairs = [(args.dataset, args.dataset)]
    elif len(datasets_a) == 1 and len(datasets_b) == 1:
        ds_pairs = [(next(iter(datasets_a)), next(iter(datasets_b)))]
    else:
        common_ds = sorted(datasets_a & datasets_b)
        ds_pairs = [(ds, ds) for ds in common_ds]

    if not ds_pairs:
        raise ValueError(
            f"No matching dataset for '{model_a}' ({sorted(datasets_a)}) "
            f"and '{model_b}' ({sorted(datasets_b)})")

    paired = []
    for ds_a, ds_b in ds_pairs:
        sa = extract_series(idx_a, ds_a, model_a)
        sb = extract_series(idx_b, ds_b, model_b)
        prefix = f'{ds_a}: ' if ds_a == ds_b and ds_a else ''
        label = f'{prefix}{model_a} vs {model_b}'
        paired.append(
            paired_comparison(label, sa, sb, margin, alpha=alpha,
                              dataset=ds_a, model_a=model_a, model_b=model_b))
    return dict(paired=paired, reported=[], skipped=[], extra=[])


def _sanitize_json(obj):
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Paired statistical tests and TOST equivalence checks.')
    parser.add_argument(
        '--preset',
        choices=['webkb', 'cora_official', 'ablation', 'heldout', 'files'],
        default=None,
        help='Built-in comparison preset (defaults to files if --a/--b set)',
    )
    parser.add_argument(
        '--results_dir',
        type=str,
        default=DEFAULT_RESULTS_DIR,
        help='Base results directory '
        '(default: benchmark/kuramoto_gnn/results)',
    )
    parser.add_argument(
        '--heldout_json',
        type=str,
        default=DEFAULT_HELDOUT_JSON,
        help='Path to trajectory_prediction.py JSON/JSON.GZ output '
        '(default: sherlock_Q/results/heldout2/trajectory_prediction.json.gz)',
    )
    parser.add_argument(
        '--margin',
        type=float,
        default=None,
        help='TOST equivalence margin in percentage points',
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.05,
        help='Significance level for TOST (default: 0.05)',
    )
    parser.add_argument(
        '--a',
        type=str,
        default=None,
        help='Model A spec for --preset files as FILE:MODEL (or MODEL)',
    )
    parser.add_argument(
        '--b',
        type=str,
        default=None,
        help='Model B spec for --preset files as FILE:MODEL (or MODEL)',
    )
    parser.add_argument(
        '--files',
        nargs='+',
        action='extend',
        default=None,
        help='Additional result files for --preset files (repeatable)',
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help='Optional dataset filter for --preset files',
    )
    parser.add_argument(
        '--out',
        type=str,
        default=None,
        help='Optional path to write full JSON output',
    )
    args = parser.parse_args(argv)
    if args.preset is None:
        if args.a is not None or args.b is not None:
            args.preset = 'files'
        else:
            parser.error("Specify '--preset' (or '--a' and '--b')")
    return args


def main(argv=None):
    args = parse_args(argv)
    default_margins = {
        'webkb': 2.0,
        'cora_official': 1.0,
        'ablation': 1.0,
        'heldout': 0.01,
        'files': 1.0,
    }
    margin = (default_margins[args.preset]
              if args.margin is None else args.margin)
    param_margin = 1.0

    if args.preset == 'webkb':
        out = run_webkb(args.results_dir, margin, args.alpha)
    elif args.preset == 'cora_official':
        out = run_cora_official(args.results_dir, margin, args.alpha)
    elif args.preset == 'ablation':
        out = run_ablation(args.results_dir, margin, args.alpha)
    elif args.preset == 'heldout':
        out = run_heldout(
            args.heldout_json, margin, args.alpha, param_margin=param_margin)
    else:
        out = run_files(args, margin, args.alpha)

    if args.preset == 'heldout':
        print(
            f'## Preset: {args.preset} '
            f'(TOST margin = +/-{margin:g} [1 - cos] / '
            f'+/-{param_margin:g} pp for param %, '
            f'alpha = {args.alpha:g})\n')
        for idx, (task_name, rows) in enumerate(out['task_tables']):
            if not rows:
                continue
            if idx > 0:
                print()
            print(f'### Task: {task_name}\n')
            print(format_paired_table(
                rows, digits=4, lower_is_better=True))
    else:
        print(
            f'## Preset: {args.preset} (TOST margin = +/-{margin:g} pp, '
            f'alpha = {args.alpha:g})\n')
        if out['paired']:
            print(format_paired_table(out['paired']))

    if out['reported']:
        print('\n### Comparison with reported values\n')
        print(format_reported_table(out['reported']))
    for line in out['extra']:
        print(f'\n{line}')
    for line in out['skipped']:
        print(f'\nSkipped: {line}')

    if args.out is not None:
        os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
        notes = dict(
            equivalence=EQUIVALENCE_NOTE,
            reported=REPORTED_NOTE,
        )
        if args.preset == 'heldout':
            notes['heldout'] = HELDOUT_NOTE
        payload = dict(
            preset=args.preset,
            margin=margin,
            alpha=args.alpha,
            paired_comparisons=out['paired'],
            reported_comparisons=out['reported'],
            extra=out['extra'],
            skipped=out['skipped'],
            notes=notes,
        )
        with open(args.out, 'w') as f:
            json.dump(_sanitize_json(payload), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
