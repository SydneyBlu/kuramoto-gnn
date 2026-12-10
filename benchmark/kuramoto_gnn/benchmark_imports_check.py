"""Checks that every experiment script's PyG imports resolve on a PR tree.

The scripts on the comparison branch import names from
`torch_geometric.contrib` (and from the rest of PyG) at module level and
inside functions. A rename in the PR, such as making a module-level name
private, breaks them without failing any test of the PR. Importing the
scripts would run their argument parsing, so this check reads their syntax
trees instead: it imports every `torch_geometric` module they name, and looks
up every name they import from one.

Usage: python benchmark_imports_check.py <directory of scripts>
(with the PR tree first on the Python path).
"""
import ast
import importlib
import os
import sys

import torch_geometric

root = sys.argv[1]
print('torch_geometric from', torch_geometric.__file__)
files = sorted(
    os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
    if f.endswith('.py'))
fails = checked = 0
for path in files:
    tree = ast.parse(open(path, encoding='utf-8').read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (
                node.module or '').split('.')[0] == 'torch_geometric':
            items = [(node.module, a.name) for a in node.names]
        elif isinstance(node, ast.Import):
            items = [(a.name, None) for a in node.names
                     if a.name.split('.')[0] == 'torch_geometric']
        else:
            continue
        for module, name in items:
            checked += 1
            where = f'{os.path.relpath(path, root)}:{node.lineno}'
            try:
                mod = importlib.import_module(module)
                if name is not None and name != '*' and not hasattr(
                        mod, name):
                    importlib.import_module(f'{module}.{name}')
            except Exception as e:
                fails += 1
                what = f'{module}.{name}' if name else module
                print(f'{where}: {what}: {type(e).__name__}: {e}')
print(f'{len(files)} scripts, {checked} imported names')
print('BENCHMARK IMPORTS', 'PASSED' if not fails else f'FAILED ({fails})')
sys.exit(1 if fails else 0)
