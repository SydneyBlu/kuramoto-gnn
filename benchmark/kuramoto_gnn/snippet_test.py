"""Checks the code blocks of the blog post against the code of the PR.

Usage (from the root of the PR tree): python snippet_test.py <blog.html>

* Blocks starting with an import are executed as written, and the shapes
  that their comments state are compared with the actual ones. The usage
  block (KuramotoGNN on Cora) and the simulator block (KarateClub) are
  recognized by their content and must each occur once.
* Excerpts consist of segments headed by a comment `# KuramotoConv.<name>()`.
  Every code line of a segment, without its comment, must appear in the
  source of that method (whitespace-normalized), and a `def` line must have
  the parameter names of the method, in order. A missing line is a failure.
* Shell blocks are listed only (the job runs the example separately).
"""
import ast
import html
import inspect
import re
import sys
import traceback

blog = open(sys.argv[1], encoding='utf-8').read()
blocks = [html.unescape(b) for b in
          re.findall(r'<pre><code>(.*?)</code></pre>', blog, flags=re.S)]
print(f'{len(blocks)} code blocks')

from torch_geometric.contrib.nn.conv import KuramotoConv  # noqa: E402


def norm(line):
    return re.sub(r'\s+', ' ', line.split('#')[0]).strip()


def def_params(line):
    tree = ast.parse(line.strip() + '\n    pass')
    return [a.arg for a in tree.body[0].args.args]


# Shapes that the comments of the executable blocks state. They are keyed by
# content rather than by block index, which shifts when blocks are added, and
# each kind of block must occur exactly once:
EXPECTED_USAGE = {'data.x': (2708, 1433), 'data.edge_index': (2, 10556),
                  'logits': (2708, 7)}
EXPECTED_SIM = {'edge_index': (2, 156), 'x0': (34, 1), 'omega': (34, 1),
                'weight': (156,), 'x_T': (34, 1), 'weight.grad': (156,),
                'omega.grad': (34, 1)}


found = {'usage': 0, 'simulator': 0}


def expected_for(code):
    if 'KarateClub' in code:
        found['simulator'] += 1
        return EXPECTED_SIM
    if 'KuramotoGNN(' in code and 'logits' in code and 'train_mask' in code:
        found['usage'] += 1
        return EXPECTED_USAGE
    return {}

fails = 0
for i, code in enumerate(blocks):
    lines = code.strip().splitlines()
    first = lines[0]
    if first.startswith(('import ', 'from ')):
        ns = {}
        try:
            exec(compile(code, f'<snippet {i}>', 'exec'), ns)
        except Exception:
            fails += 1
            print(f'[{i}] FAILED to execute:')
            traceback.print_exc()
            continue
        print(f'[{i}] executed OK')
        for expr, shape in expected_for(code).items():
            try:
                got = tuple(eval(expr, ns).shape)
            except Exception as e:  # e.g. omega.grad is None
                fails += 1
                print(f'      {expr}: FAILED ({type(e).__name__}: {e})')
                continue
            ok = got == shape
            fails += not ok
            print(f'      {expr}: {got} {"OK" if ok else f"!= {shape}"}')
        if 'r' in ns and 'weight' in ns:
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
        print(f'[{i}] shell block (not executed here): {first[:70]}')
for kind, count in found.items():
    if count != 1:
        fails += 1
        print(f'{kind} block: found and executed {count} times, expected once')
print('SNIPPETS', 'PASSED' if fails == 0 else f'FAILED ({fails})')
sys.exit(1 if fails else 0)
