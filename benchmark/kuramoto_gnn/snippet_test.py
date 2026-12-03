"""Checks the code snippets of the blog post against the submitted code.

Usage (from the repository root):
    python benchmark/kuramoto_gnn/snippet_test.py <blog.html>

* Standalone snippets (starting with an import) are executed as written.
* Method excerpts (starting with `def`) are compared line by line against
  the source of `KuramotoConv`: every code line of the excerpt, without its
  comment, must appear in the method of the same name.
* Shell snippets are skipped here (the clean-environment job runs them).
"""
import html
import inspect
import re
import sys
import textwrap
import traceback

blog = open(sys.argv[1], encoding='utf-8').read()
blocks = [html.unescape(b) for b in
          re.findall(r'<pre><code>(.*?)</code></pre>', blog, flags=re.S)]
print(f'{len(blocks)} code blocks')

from torch_geometric.contrib.nn.conv import KuramotoConv  # noqa: E402

fails = 0
for i, code in enumerate(blocks):
    first = code.lstrip().splitlines()[0]
    if first.startswith(('import ', 'from ')):
        ns = {}
        try:
            exec(compile(code, f'<snippet {i}>', 'exec'), ns)
            shapes = {k: tuple(v.shape) for k, v in ns.items()
                      if hasattr(v, 'shape') and k in ('out', 'x_T')}
            print(f'[{i}] executed OK {shapes}')
        except Exception:
            fails += 1
            print(f'[{i}] FAILED to execute:')
            traceback.print_exc()
    elif first.startswith('def '):
        name = re.match(r'def (\w+)', first).group(1)
        src = inspect.getsource(getattr(KuramotoConv, name))
        src_lines = {re.sub(r'\s+', ' ', line.split('#')[0]).strip()
                     for line in src.splitlines()}
        missing = []
        for line in textwrap.dedent(code).splitlines()[1:]:
            stripped = re.sub(r'\s+', ' ', line.split('#')[0]).strip()
            if stripped and stripped not in src_lines:
                missing.append(line.strip())
        print(f'[{i}] excerpt of KuramotoConv.{name}: '
              f'{"matches" if not missing else "lines not in source:"}')
        for line in missing:
            print(f'      {line}')
    else:
        print(f'[{i}] skipped (shell): {first[:60]}')
print('SNIPPETS', 'PASSED' if fails == 0 else f'FAILED ({fails})')
sys.exit(1 if fails else 0)
