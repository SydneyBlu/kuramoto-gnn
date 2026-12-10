"""Runs the Python code blocks of a PR body in order, in one namespace.

    python pr_body_snippets.py <PR_BODY.md> <planetoid root> [checkpoint.pt]

The Planetoid block's root '/tmp/Planetoid' is replaced by <planetoid root>
(an existing copy of the dataset, so nothing is downloaded), and the
checkpoint block's 'model.pt' by [checkpoint.pt]; without a checkpoint, the
checkpoint block is skipped. Prints which torch_geometric was imported, so a
run in a fresh environment shows that the installed package was used.
"""
import re
import sys

body, root = sys.argv[1], sys.argv[2]
ckpt = sys.argv[3] if len(sys.argv) > 3 else None
blocks = re.findall(r'```python\n(.*?)```', open(body).read(), re.S)
print(len(blocks), 'python blocks')
ns = {'__name__': '__main__'}
for i, code in enumerate(blocks):
    first = code.splitlines()[0]
    if "torch.load('model.pt'" in code:
        if ckpt is None:
            print(f'[{i}] skipped (no checkpoint given): {first}')
            continue
        assert code.count("'model.pt'") == 1
        code = code.replace("'model.pt'", repr(ckpt))
    if "root='/tmp/Planetoid'" in code:
        assert code.count("'/tmp/Planetoid'") == 1
        code = code.replace("'/tmp/Planetoid'", repr(root))
    print(f'[{i}] running: {first}')
    exec(compile(code, f'<block {i}>', 'exec'), ns)
    for name in ['out', 'logits']:
        if name in ns and hasattr(ns[name], 'shape'):
            print(f'      {name}: {tuple(ns[name].shape)}')
    print(f'[{i}] OK')

import torch_geometric  # noqa: E402

print('torch_geometric', torch_geometric.__version__, 'from',
      torch_geometric.__file__)
assert tuple(ns['out'].shape) == (4, 8)
assert tuple(ns['logits'].shape) == (2708, 7)
if ckpt is not None:
    assert ns['model'].training is False, 'model not in eval mode'
    print('reloaded model in eval mode')
print('PR BODY SNIPPETS PASSED')
