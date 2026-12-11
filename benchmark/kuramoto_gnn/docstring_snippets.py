"""Runs the code examples in the Kuramoto docstrings.

    python docstring_snippets.py <pyg tree> <planetoid root> <work dir>

1. Every `.. code-block:: python` block of the class docstrings of
   `KuramotoConv` and `KuramotoGNN`, in order, each in a fresh namespace
   that holds `torch`, `KuramotoConv`, `KuramotoGNN`, and, for the
   released-code recipe, `in_channels`, `num_classes`, `x` and `edge_index`
   of Cora (the recipe uses `"dopri5"`, so this needs `torchdiffeq`).
2. The two code blocks of the docstring of `examples/contrib/kuramoto_gnn.py`
   (reloading a checkpoint, and the step-size check), after training the
   example for 5 epochs with `--checkpoint`, with `data` loaded as in the
   script.
"""
import os.path as osp
import re
import subprocess
import sys
import textwrap

tree, root, work = sys.argv[1:4]
sys.path.insert(0, tree)

import torch  # noqa: E402

import torch_geometric.transforms as T  # noqa: E402
from torch_geometric.contrib.nn.conv import KuramotoConv  # noqa: E402
from torch_geometric.contrib.nn.models import KuramotoGNN  # noqa: E402
from torch_geometric.datasets import Planetoid  # noqa: E402

print('torch_geometric from', sys.modules['torch_geometric'].__file__)
dataset = Planetoid(root, 'Cora', transform=T.NormalizeFeatures())
data = dataset[0]


def code_blocks(doc):
    """Returns the dedented `.. code-block:: python` blocks of `doc`."""
    lines = doc.splitlines()
    blocks = []
    for i, line in enumerate(lines):
        if line.strip() != '.. code-block:: python':
            continue
        indent = len(line) - len(line.lstrip())
        body = []
        for nxt in lines[i + 1:]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= indent:
                break
            body.append(nxt)
        blocks.append(textwrap.dedent('\n'.join(body)).strip('\n'))
    return blocks


n = 0
for cls in [KuramotoConv, KuramotoGNN]:
    for code in code_blocks(cls.__doc__):
        ns = {
            '__name__': '__main__', 'torch': torch,
            'KuramotoConv': KuramotoConv, 'KuramotoGNN': KuramotoGNN,
            'in_channels': dataset.num_features,
            'num_classes': dataset.num_classes, 'x': data.x,
            'edge_index': data.edge_index
        }
        first = code.splitlines()[0]
        print(f'[{cls.__name__} block {n}] running: {first}')
        exec(compile(code, f'<{cls.__name__} block {n}>', 'exec'), ns)
        for name in ['out', 'logits']:
            if name in ns and hasattr(ns[name], 'shape'):
                assert torch.isfinite(ns[name]).all(), name
                print(f'      {name}: {tuple(ns[name].shape)}, finite')
        n += 1
assert n == 3, f'expected 3 class docstring blocks, found {n}'

example = osp.join(tree, 'examples', 'contrib', 'kuramoto_gnn.py')
doc = re.match(r'"""(.*?)"""', open(example).read(), re.S).group(1)
paragraphs = re.split(r'\n\s*\n', doc)
code = [textwrap.dedent(p) for p in paragraphs if p.startswith('    ')]
reload = [c for c in code if 'checkpoint = torch.load' in c]
check = [c for c in code if 'fine = KuramotoGNN' in c]
assert len(reload) == 1 and len(check) == 1, (len(reload), len(check))

ckpt = osp.join(work, 'docstring_model.pt')
subprocess.run([
    sys.executable, example, '--dataset', 'Cora', '--epochs', '5', '--seed',
    '0', '--checkpoint', ckpt
], check=True)
ns = {'__name__': '__main__', 'torch': torch, 'KuramotoGNN': KuramotoGNN,
      'data': data}
code = reload[0]
assert code.count("'model.pt'") == 1
print('[example] running the checkpoint block')
exec(compile(code.replace("'model.pt'", repr(ckpt)), '<example reload>',
             'exec'), ns)
assert ns['model'].training is False
print('[example] running the step-size block')
exec(compile(check[0], '<example step size>', 'exec'), ns)
print(f"      agree: {float(ns['agree']):.4f}, diff: {float(ns['diff']):.3e}, "
      f"step sizes {ns['model'].conv.step_size} / {ns['fine'].conv.step_size}")
assert ns['fine'].conv.step_size == ns['model'].conv.step_size / 2
assert 0.0 <= float(ns['agree']) <= 1.0
print('DOCSTRING SNIPPETS PASSED')
