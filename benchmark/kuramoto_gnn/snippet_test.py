"""Checks the code blocks of the blog post against the code of the PR.

Usage (from the root of the PR tree, with Planetoid data in data/Planetoid):

    python snippet_test.py <blog.html> [<commit under test>] [--branch <name>]

* Python blocks that start with an import are executed as written, in order.
  A block that uses names it does not define itself continues the last block
  executed before it (as in one notebook session) and runs in a copy of that
  block's namespace. A block that does not start with an import also
  continues the last executed block if it defines no function or class and
  reads only names of that block's namespace (a tutorial split into several
  blocks). A block that only needs a loaded ``data`` and comes
  before any other block (the API teaser) runs with Cora loaded as in the
  usage block. The shapes that the comments state are compared with the
  actual ones. The usage block (KuramotoGNN on Cora, possibly split into
  consecutive blocks that continue each other) and the simulator block
  (KarateClub) are recognized by their content; the usage block must occur
  once, the simulator block at most once.
* Literal excerpts consist of segments headed by a comment
  ``# KuramotoConv.<name>()``. Every code line of a segment, without its
  comment, must appear in the source of that method (whitespace-normalized),
  and a ``def`` line must have the parameter names of the method, in order.
* Simplified excerpts (other Python blocks) are not executed. A function they
  define with the name of a KuramotoConv method must use parameter names of
  that method, in the method's order.
* Shell blocks are listed. With a commit under test, a commit hash pinned in a
  shell block must be that commit.
* With ``--branch``, the post must install that branch instead of a pinned
  commit: each ``git clone`` must clone it (``-b <name>``), each ``git+`` URL
  must name it after ``@``, no shell block may check out, switch to or reset to
  a revision, and no code block may contain a commit hash. At least one
  shell block must clone the branch.
"""
import ast
import builtins
import html
import inspect
import re
import sys
import traceback

argv = sys.argv[1:]
branch = None
if '--branch' in argv:
    k = argv.index('--branch')
    branch = argv[k + 1]
    del argv[k:k + 2]
blog = open(argv[0], encoding='utf-8').read()
commit = argv[1] if len(argv) > 1 else None
HEX40 = r'\b[0-9a-f]{40}\b'
GIT_URL_REF = r'git\+https?://[^\s\'"@]+@([^\s\'"#]+)'
if branch is not None:
    print(f'installation from branch {branch}'
          f'{f" (commit under test {commit[:9]})" if commit else ""}')
blocks = [html.unescape(b) for b in
          re.findall(r'<pre><code>(.*?)</code></pre>', blog, flags=re.S)]
print(f'{len(blocks)} code blocks')

from torch_geometric.contrib.nn.conv import KuramotoConv  # noqa: E402


def norm(line):
    return re.sub(r'\s+', ' ', line.split('#')[0]).strip()


def def_params(line):
    tree = ast.parse(line.strip() + '\n    pass')
    return [a.arg for a in tree.body[0].args.args]


def free_names(tree):
    """Names a block reads but neither assigns, imports nor defines."""
    loaded, bound = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (bound if isinstance(node.ctx, ast.Store) else loaded).add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split('.')[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
    return loaded - bound - set(dir(builtins))


def is_subsequence(part, whole):
    it = iter(whole)
    return all(name in it for name in part)


# Shapes that the comments of the executable blocks state. They are keyed by
# content rather than by block index, which shifts when blocks are added:
EXPECTED_USAGE = {'data.x': (2708, 1433), 'data.edge_index': (2, 10556),
                  'logits': (2708, 7)}
EXPECTED_TEASER = {'logits': (2708, 7)}
EXPECTED_STEP = {'coarse_logits': (2708, 7), 'fine_logits': (2708, 7)}
EXPECTED_LAYER = {'out': (4, 8)}
EXPECTED_PHASES = {'phases': (4, 8)}
EXPECTED_SIM = {'edge_index': (2, 156), 'x0': (34, 1), 'omega': (34, 1),
                'weight': (156,), 'x_T': (34, 1), 'weight.grad': (156,),
                'omega.grad': (34, 1)}
found = {'usage': 0, 'simulator': 0}


def expected_for(code, chain, ns):
    # `chain` holds the code of all blocks that this block continues, and
    # itself, such that a usage block split into several blocks is
    # recognized (once) when its last part has run:
    if 'KarateClub' in code:
        found['simulator'] += 1
        return EXPECTED_SIM
    if not ns.get('__usage__') and all(
            t in chain for t in ('KuramotoGNN(', 'logits', 'train_mask')):
        found['usage'] += 1
        ns['__usage__'] = True
        return EXPECTED_USAGE
    if 'KuramotoGNN(' in code and 'logits' in code and \
            'train_mask' not in code:
        return EXPECTED_TEASER
    if 'fine_logits' in code:
        return EXPECTED_STEP
    if 'KuramotoConv(' in code and 'out = conv(' in code:
        return EXPECTED_LAYER
    if 'KuramotoConv(' in code and 'phases = conv(' in code:
        return EXPECTED_PHASES
    return {}


def cora_namespace():
    from torch_geometric.datasets import Planetoid
    from torch_geometric.transforms import NormalizeFeatures
    dataset = Planetoid('data/Planetoid', 'Cora',
                        transform=NormalizeFeatures())
    return {'data': dataset[0]}


fails = 0
last_ns = None
branch_clones = 0


def branch_install_fails(code):
    """Checks the installation commands of a shell block in branch mode."""
    global branch_clones
    n = 0
    for line in code.splitlines():
        cmd = line.split('#')[0].strip()
        clone = re.match(r'git\s+clone\b(.*)', cmd)
        if clone:
            opts, name = clone.group(1).split(), None
            for k, opt in enumerate(opts):
                if opt in ('-b', '--branch') and k + 1 < len(opts):
                    name = opts[k + 1]
                elif opt.startswith('--branch='):
                    name = opt.split('=', 1)[1]
            ok = name == branch
            n += not ok
            branch_clones += ok
            print(f'      git clone of branch {name}: '
                  f'{"OK" if ok else f"expected -b {branch}"}')
        if re.match(r'git\s+(checkout|switch|reset)\b', cmd):
            n += 1
            print(f'      {cmd}: the post must install branch {branch}, '
                  f'not a revision')
        for ref in re.findall(GIT_URL_REF, cmd):
            ok = ref == branch
            n += not ok
            print(f'      git+ URL at @{ref}: '
                  f'{"OK" if ok else f"expected @{branch}"}')
    return n

for i, code in enumerate(blocks):
    lines = code.strip().splitlines()
    first = lines[0]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = None
    if branch is not None:
        for pin in re.findall(HEX40, code):
            fails += 1
            print(f'[{i}] commit hash {pin[:9]} in a code block: the post must '
                  f'install branch {branch}, not a commit')
    if tree is None:
        print(f'[{i}] shell block (not executed here): {first[:70]}')
        if branch is not None:
            fails += branch_install_fails(code)
            continue
        for pin in re.findall(HEX40, code):
            ok = commit is None or pin.startswith(commit) or \
                commit.startswith(pin)
            fails += not ok
            print(f'      pinned commit {pin[:9]}: '
                  f'{"OK" if ok else f"is not the commit under test {commit[:9]}"}')
        continue
    is_import = first.startswith(('import ', 'from '))
    continues = False
    if not is_import and last_ns is not None and not any(
            isinstance(node, (ast.FunctionDef, ast.ClassDef))
            for node in tree.body):
        free = free_names(tree)
        continues = bool(free) and 'self' not in free and \
            free <= set(last_ns)
    if is_import or continues:
        free = free_names(tree)
        if not free:
            ns, how, chain = {}, 'standalone', code
        elif last_ns is not None and free <= set(last_ns):
            ns, how = dict(last_ns), f'continues block {last_ns["__block__"]}'
            chain = last_ns['__chain__'] + '\n' + code
        elif last_ns is None and free == {'data'}:
            ns, how = cora_namespace(), 'with Cora loaded as `data`'
            chain = code
        else:
            fails += 1
            print(f'[{i}] FAILED: undefined names {sorted(free)}')
            continue
        try:
            exec(compile(code, f'<snippet {i}>', 'exec'), ns)
        except Exception:
            fails += 1
            print(f'[{i}] FAILED to execute ({how}):')
            traceback.print_exc()
            continue
        ns['__block__'] = i
        ns['__chain__'] = chain
        last_ns = ns
        print(f'[{i}] executed OK ({how})')
        for expr, shape in expected_for(code, chain, ns).items():
            try:
                got = tuple(eval(expr, ns).shape)
            except Exception as e:  # e.g. omega.grad is None
                fails += 1
                print(f'      {expr}: FAILED ({type(e).__name__}: {e})')
                continue
            ok = got == shape
            fails += not ok
            print(f'      {expr}: {got} {"OK" if ok else f"!= {shape}"}')
        if 'r' in ns and 'weight' in ns and 'KarateClub' in code:
            import torch
            g = ns['weight'].grad
            finite = bool(torch.isfinite(g).all())
            fails += not finite
            print(f'      r = {float(ns["r"]):.4f}, |dr/da| max '
                  f'{float(g.abs().max()):.3e}, finite: {finite}')
    elif re.match(r'# KuramotoConv\.\w+\(\)', first):
        name, segment_fails = None, 0
        for line in lines:
            m = re.match(r'# KuramotoConv\.(\w+)\(\)', line)
            if m:
                name = m.group(1)
                method = getattr(KuramotoConv, name)
                src = {norm(s) for s in inspect.getsource(method).splitlines()}
                params = list(inspect.signature(method).parameters)
                print(f'[{i}] excerpt of KuramotoConv.{name}:')
                continue
            stripped = norm(line)
            if not stripped:
                continue
            if stripped.startswith('def '):
                ok = def_params(stripped) == params
                print(f'      def line: parameters '
                      f'{"match" if ok else f"differ from {params}"}')
            else:
                ok = stripped in src
                if not ok:
                    print(f'      NOT IN SOURCE: {line.strip()}')
            segment_fails += not ok
        fails += segment_fails
        print(f'      {"all lines found" if not segment_fails else f"{segment_fails} lines not found"}')
    else:
        print(f'[{i}] simplified excerpt (not executed): {first[:60]}')
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            method = getattr(KuramotoConv, node.name, None)
            if not inspect.isfunction(method):
                print(f'      def {node.name}: local function')
                continue
            part = [a.arg for a in node.args.args]
            params = list(inspect.signature(method).parameters)
            ok = is_subsequence(part, params)
            fails += not ok
            print(f'      def {node.name}{tuple(part)}: '
                  f'{"parameters of KuramotoConv." + node.name if ok else f"not a subsequence of {params}"}')
# Since blog 59019f01e, the post links the simulator example instead of
# including it, so that block is optional (at most once):
for kind, count in found.items():
    if count != 1 and not (kind == 'simulator' and count == 0):
        fails += 1
        print(f'{kind} block: found and executed {count} times, expected once')
    elif count == 0:
        print(f'{kind} block: not in the post (optional)')
if branch is not None and branch_clones == 0:
    fails += 1
    print(f'no shell block clones branch {branch}')
print('SNIPPETS', 'PASSED' if fails == 0 else f'FAILED ({fails})')
sys.exit(1 if fails else 0)
