"""Compares the per-test outcomes of the two full-suite logs that exist.

Both pytest runs stopped at the job's time limit, before pytest wrote its
JUnit XML, so this reads the outcomes from the verbose logs instead
(``test/...::name[params] PASSED`` and so on). A test whose outcome landed
on a later line, after output the test printed, is counted as started
without a result.

Usage: python partial_compare.py pytest_pr.log pytest_base.log
"""
import re
import sys
from collections import Counter

LINE = re.compile(r'^(test/\S+::\S+)(?: .*?)? '
                  r'(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\b')
BAD = {'FAILED', 'ERROR'}


def parse(path):
    text = open(path, errors='replace').read()
    outcomes = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if m:
            outcomes[m.group(1)] = m.group(2)
    started = re.findall(r'^(test/\S+::\S+)', text, re.M)
    return outcomes, started


pr, pr_started = parse(sys.argv[1])
base, base_started = parse(sys.argv[2])
for name, res, started in (('PR tree', pr, pr_started),
                           ('base', base, base_started)):
    print(f'{name}: {len(set(started))} tests started, {len(res)} with an '
          f'outcome: {dict(sorted(Counter(res.values()).items()))}; '
          f'last started: {started[-1]}')
common = set(pr) & set(base)
print(f'tests with an outcome on both trees: {len(common)}')
groups = [
    ('REGRESSIONS (failed or error on the PR tree only)',
     [t for t in common if pr[t] in BAD and base[t] not in BAD]),
    ('failed or error on both trees',
     [t for t in common if pr[t] in BAD and base[t] in BAD]),
    ('failed or error on the base only',
     [t for t in common if base[t] in BAD and pr[t] not in BAD]),
]
for title, tests in groups:
    print(f'== {title}: {len(tests)}')
    for t in sorted(tests):
        print(f'   {t} (PR {pr[t]}, base {base[t]})')
only_pr = [t for t in pr if t not in set(base_started)]
kuramoto = [t for t in only_pr if 'kuramoto' in t]
print(f'== tests with an outcome on the PR tree, not started on the base: '
      f'{len(only_pr)}; Kuramoto tests among them: {len(kuramoto)} '
      f'{dict(sorted(Counter(pr[t] for t in kuramoto).items()))}')
for t in only_pr:
    if 'kuramoto' not in t:
        print(f'   {t} ({pr[t]}; the base run stopped before it)')
regressions = groups[0][1]
print('PARTIAL FULL SUITE', 'NO REGRESSIONS' if not regressions else
      f'{len(regressions)} REGRESSIONS')
