"""Reloads a checkpoint of examples/contrib/kuramoto_gnn.py as the example's
docstring shows, and checks that it reproduces the restored model's accuracies.

    python reload_check.py <checkpoint.pt> <log of the run that saved it> [tol]

Run from the root of the PR tree (the dataset is read from data/Planetoid, as
the example reads it). The checkpoint is loaded exactly as in the docstring
(torch.load's default weights_only=True since torch 2.6):

    checkpoint = torch.load('model.pt', map_location='cpu')
    model = KuramotoGNN(**checkpoint['model_kwargs'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()  # Disable dropout.

The model is evaluated on CPU; without tol, the printed validation and test
accuracies must equal the 'Restored model:' line of the log. With tol (e.g.,
for a checkpoint saved on a GPU), each may differ from it by at most tol.
"""
import re
import sys

import torch

import torch_geometric.transforms as T
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.datasets import Planetoid

path, log = sys.argv[1], sys.argv[2]
tol = float(sys.argv[3]) if len(sys.argv) > 3 else None
print('torch', torch.__version__)

checkpoint = torch.load(path, map_location='cpu')
print('keys:', sorted(checkpoint))
print('model_kwargs:', checkpoint['model_kwargs'])
print('args:', checkpoint['args'])
model = KuramotoGNN(**checkpoint['model_kwargs'])
missing = model.load_state_dict(checkpoint['state_dict'])
print('load_state_dict:', missing)
model.eval()  # Disable dropout.
print('training mode after eval():', model.training)

args = checkpoint['args']
assert args['sparse'] is False and args['sparse_backend'] is None, args
dataset = Planetoid('data/Planetoid', args['dataset'],
                    transform=T.NormalizeFeatures())
data = dataset[0]
with torch.no_grad():
    pred = model(data.x, data.edge_index).argmax(dim=-1)
accs = [
    int((pred[m] == data.y[m]).sum()) / int(m.sum())
    for m in [data.val_mask, data.test_mask]
]
line = f'Restored model: Val: {accs[0]:.4f}, Test: {accs[1]:.4f}'
print('reloaded:', line)

logged = re.findall(r'^Restored model: .*$', open(log).read(), re.M)
print('logged:  ', logged)
if tol is None:
    assert logged == [line], 'MISMATCH'
    print('match')
else:
    va, te = (float(v) for v in re.findall(r'[0-9]+\.[0-9]+', logged[0]))
    d = max(abs(va - accs[0]), abs(te - accs[1]))
    print(f'max |difference| {d:.4f} (tol {tol})')
    assert d <= tol, 'MISMATCH'
    print('within tolerance')
