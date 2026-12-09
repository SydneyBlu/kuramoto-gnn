"""Diagnoses a logit difference between the official model and 'PyG
(official options)' (compare_official.py) in eval mode, for one-at-a-time
changes to the stored settings, and in float64.

Usage (from benchmark/kuramoto_gnn of the tree):
    python diag_logits.py <official src> <dataset> <time> <coupling>
"""
import sys

src, name, time, coupling = sys.argv[1:5]
sys.argv = [
    'compare_official.py', '--official_src', src, '--dataset', name,
    '--time', time, '--coupling', coupling, '--threads', '4'
]
import compare_official as cmp  # noqa: E402
import torch  # noqa: E402
from GNN import GNN  # noqa: E402

from data import get_dataset  # noqa: E402

base = cmp.make_opt()
dataset = get_dataset(base, cmp.args.data_root, base['not_lcc'])
data = dataset.data
edge_index = data.edge_index.flip([0])
print(f'{name}: {data.num_nodes} nodes, {edge_index.size(1)} edges, '
      f"self-loops in the graph: {int((edge_index[0] == edge_index[1]).sum())}",
      flush=True)

VARIANTS = {
    'stored': {},
    'float64': {},
    'self_loop_weight=1': dict(self_loop_weight=1),
    'tol_scale=1': dict(tol_scale=1.0),
    'heads=1': dict(heads=1),
    'attention_dim=16': dict(attention_dim=16),
    'attention_norm_idx=0': dict(attention_norm_idx=0),
    'square_plus=False': dict(square_plus=False),
}

for variant, change in VARIANTS.items():
    opt = {**base, **change}
    torch.manual_seed(0)
    official = GNN(opt, dataset)
    model = cmp.make_pyg_model(opt, dataset)
    cmp.copy_weights(official, model)
    official.eval()
    model.eval()
    x = data.x
    if variant == 'float64':
        official.double()
        model.double()
        official.odeblock.odefunc.edge_weight = (
            official.odeblock.odefunc.edge_weight.double())
        x = x.double()
    alphas = []
    handle = model.conv.register_edge_update_forward_hook(
        lambda module, inputs, out: alphas.append(out))
    try:
        with torch.no_grad():
            official.resetNFE()
            out1 = official(x)[0]
            nfe1 = official.getNFE()
            out2 = model(x, edge_index)
        att1 = official.odeblock.odefunc.attention_weights.mean(dim=1)
        att = (f'attention max abs diff '
               f'{(att1 - alphas[0]).abs().max():.2e} (max '
               f'{att1.abs().max():.2e})' if att1.shape == alphas[0].shape
               else f'attention shapes {tuple(att1.shape)} vs '
               f'{tuple(alphas[0].shape)}')
        print(f'{variant:22s} logits max abs diff '
              f'{(out1 - out2).abs().max():.2e} (max {out1.abs().max():.2e}), '
              f'{att}, NFE official {nfe1}', flush=True)
    except Exception as e:  # Report and go on with the next variant.
        print(f'{variant:22s} failed: {type(e).__name__}: {e}', flush=True)
    handle.remove()
