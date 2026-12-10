"""Runs the code cells of the blog's tutorial notebook against the PR tree.

Usage (from the root of the PR tree):

    python nb_run.py <notebook> [<commit>] [--out <executed.ipynb>]
                     [--numerics <file.json>] [--branch <name>]

The cells run in order in one namespace, as in a Jupyter session; this is not
a Jupyter kernel. The installation cell is not run (the PR tree is on
PYTHONPATH instead); with a commit under test, every commit hash it pins must
be that commit. Top-level statements that read the installed package's
VCS record (direct_url.json / vcs_info) cannot hold for a tree on PYTHONPATH:
they are not run either, and the commit hashes they pin are checked the same
way; the rest of their cell runs. With --out, a copy of the notebook is written with each
cell's printed output (and the value of a final expression) as its outputs;
the installation cell keeps none. With --numerics, the notebook's
``validation_results`` are written as JSON.

With --branch, the notebook must install that branch instead of a pinned
commit: the installation cell must install at least one ``git+`` URL, every
``git+`` URL must name the branch after ``@``, and no code cell may contain a
commit hash. VCS statements that read ``requested_revision`` must compare it
with the branch name.
"""
import argparse
import ast
import contextlib
import copy
import io
import json
import re
import sys
import traceback

parser = argparse.ArgumentParser()
parser.add_argument('notebook')
parser.add_argument('commit', nargs='?')
parser.add_argument('--out')
parser.add_argument('--numerics')
parser.add_argument('--branch')
args = parser.parse_args()

nb = json.load(open(args.notebook, encoding='utf-8'))
commit = args.commit
branch = args.branch
HEX40 = r'\b[0-9a-f]{40}\b'
GIT_URL_REF = r'git\+https?://[^\s\'"@]+@([^\s\'"#]+)'
if branch is not None:
    print(f'installation from branch {branch}'
          f'{f" (commit under test {commit[:9]})" if commit else ""}')
executed = copy.deepcopy(nb)


class Tee(io.StringIO):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def write(self, s):
        self.stream.write(s)
        return super().write(s)


def run_cell(src, name, ns):
    """Executes a cell; returns the repr of a final expression, if any."""
    tree = ast.parse(src)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    exec(compile(tree, name, 'exec'), ns)
    if last is not None:
        value = eval(compile(last, name, 'eval'), ns)
        if value is not None:
            return repr(value)
    return None


def stream(name, text):
    return {'output_type': 'stream', 'name': name,
            'text': text.splitlines(keepends=True)}


ns = {'__name__': '__main__'}
fails = 0
count = 0
code_cells = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
print(f'{len(code_cells)} code cells')
for i in code_cells:
    src = ''.join(nb['cells'][i]['source'])
    cell = executed['cells'][i]
    cell['outputs'], cell['execution_count'] = [], None
    if branch is not None:
        for pin in re.findall(HEX40, src):
            fails += 1
            print(f'[cell {i}] commit hash {pin[:9]}: the notebook must '
                  f'install branch {branch}, not a commit')
    if 'pip' in src and 'install' in src:
        print(f'[cell {i}] installation cell (not run)')
        if branch is not None:
            refs = re.findall(GIT_URL_REF, src)
            for ref in refs:
                ok = ref == branch
                fails += not ok
                print(f'      git+ URL at @{ref}: '
                      f'{"OK" if ok else f"expected @{branch}"}')
            if not refs:
                fails += 1
                print(f'      no git+ URL of branch {branch}')
            continue
        for pin in re.findall(HEX40, src):
            ok = commit is None or pin.startswith(commit) or \
                commit.startswith(pin)
            fails += not ok
            print(f'      pinned commit {pin[:9]}: '
                  f'{"OK" if ok else f"is not the commit under test {commit[:9]}"}')
        continue
    vcs = [line for line in src.splitlines()
           if re.search(r'direct_url\.json|vcs_info', line) and
           not line[:1].isspace()]
    if vcs:
        rest = '\n'.join(line for line in src.splitlines() if line not in vcs)
        try:
            ast.parse(rest)
        except SyntaxError:
            rest = src  # not separable: run the whole cell as written
        else:
            print(f'[cell {i}] VCS check (not run): {len(vcs)} lines')
            text = '\n'.join(vcs)
            if branch is not None and 'requested_revision' in text:
                ok = re.search(rf'[\'"]{re.escape(branch)}[\'"]', text)
                fails += not ok
                print(f'      requested_revision vs. branch {branch}: '
                      f'{"OK" if ok else "the branch name is missing"}')
            for pin in re.findall(HEX40, text):
                ok = commit is None or pin.startswith(commit) or \
                    commit.startswith(pin)
                fails += not ok
                print(f'      pinned commit {pin[:9]}: '
                      f'{"OK" if ok else f"is not the commit under test {commit[:9]}"}')
        src = rest
    count += 1
    cell['execution_count'] = count
    print(f'[cell {i}] running', flush=True)
    out, err = Tee(sys.stdout), Tee(sys.stderr)
    result, error = None, None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            result = run_cell(src, f'<cell {i}>', ns)
        except Exception as e:
            error = e
            traceback.print_exc()
    if err.getvalue():
        cell['outputs'].append(stream('stderr', err.getvalue()))
    if out.getvalue():
        cell['outputs'].append(stream('stdout', out.getvalue()))
    if result is not None:
        cell['outputs'].append({'output_type': 'execute_result',
                                'execution_count': count, 'metadata': {},
                                'data': {'text/plain': [result]}})
    if error is not None:
        fails += 1
        cell['outputs'].append({
            'output_type': 'error', 'ename': type(error).__name__,
            'evalue': str(error), 'traceback': []})
        print(f'[cell {i}] FAILED')
    sys.stdout.flush()
if 'validation_results' in ns:
    print('validation_results:',
          json.dumps(ns['validation_results'], indent=2))
    if args.numerics:
        with open(args.numerics, 'w') as f:
            f.write(json.dumps(ns['validation_results'], indent=2) + '\n')
if args.out:
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(json.dumps(executed, indent=1, ensure_ascii=False) + '\n')
    print(f'executed notebook written to {args.out}')
print('NOTEBOOK', 'PASSED' if fails == 0 else f'FAILED ({fails})')
sys.exit(1 if fails else 0)
