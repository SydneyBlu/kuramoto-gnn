"""Reloads a checkpoint of examples/contrib/kuramoto_gnn.py as the example's
docstring shows, and checks that it reproduces the restored model's accuracies.

    python reload_check.py <checkpoint.pt> <log of the run that saved it>

Run from the root of the PR tree (the dataset is read from data/Planetoid, as
the example reads it). The checkpoint is loaded with torch.load's default
arguments (weights_only=True since torch 2.6), exactly as in the docstring:

    checkpoint = torch.load('model.pt')
    model = KuramotoGNN(**checkpoint['model_kwargs'])
    model.load_state_dict(checkpoint['state_dict'])

The model is evaluated on CPU in eval mode; the printed validation and test
accuracies must equal the 'Restored model:' line of the log.
"""
import re
import sys

import torch

import torch_geometric.transforms as T
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.datasets import Planetoid

path, log = sys.argv[1], sys.argv[2]
print('torch', torch.__version__)

checkpoint = torch.load(path)
print('keys:', sorted(checkpoint))
print('model_kwargs:', checkpoint['model_kwargs'])
print('args:', checkpoint['args'])
model = KuramotoGNN(**checkpoint['model_kwargs'])
missing = model.load_state_dict(checkpoint['state_dict'])
print('load_state_dict:', missing)

args = checkpoint['args']
assert args['sparse'] is False and args['sparse_backend'] is None, args
dataset = Planetoid('data/Planetoid', args['dataset'],
                    transform=T.NormalizeFeatures())
data = dataset[0]
model.eval()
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
assert logged == [line], 'MISMATCH'
print('match')
