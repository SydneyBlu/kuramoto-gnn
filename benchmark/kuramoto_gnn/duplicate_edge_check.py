"""Counts duplicate edges in the graphs of the experiments.

`KuramotoConv` merges duplicate edges since the PR's commit "Merge duplicate
Kuramoto edges, validate coupling and solver options": with attention, the
copies of an edge become one edge with one coefficient, and without
attention, their weights are summed. Results computed before that commit
carry over only to graphs without duplicates. This script loads every graph
the way the experiment scripts load it, including their transforms, and
prints the number of edges and of duplicate (source, target) pairs as
`KuramotoConv` receives them, before it adds self-loops.

Usage (from the repository root, with `benchmark/kuramoto_gnn` on the path):
    python benchmark/kuramoto_gnn/duplicate_edge_check.py \
        --official_src <official repository>/src --data_root data
"""
import argparse
import os.path as osp
import sys

import torch

import torch_geometric.transforms as T
from torch_geometric.datasets import Actor, KarateClub, Planetoid

parser = argparse.ArgumentParser()
parser.add_argument('--official_src', type=str, required=True)
parser.add_argument('--data_root', type=str, required=True)
args = parser.parse_args()


def count(name, edge_index, num_nodes, source):
    edge_index = edge_index.cpu()
    key = edge_index[0] * num_nodes + edge_index[1]
    num_edges = key.numel()
    duplicates = num_edges - key.unique().numel()
    loops = edge_index[0] == edge_index[1]
    loop_key = key[loops]
    duplicate_loops = loop_key.numel() - loop_key.unique().numel()
    print(f'{name:<16} {num_nodes:>7} nodes {num_edges:>8} edges '
          f'{duplicates:>6} duplicate pairs {int(loops.sum()):>6} self-loops '
          f'{duplicate_loops:>4} duplicate self-loops   ({source})')
    return duplicates


total = 0
# Planetoid public splits (common.py, public_split.py, oversmoothing.py and
# the study), with the transform of the scripts:
for name in ['Cora', 'CiteSeer', 'PubMed']:
    dataset = Planetoid(osp.join(args.data_root, 'Planetoid'), name,
                        transform=T.NormalizeFeatures())
    data = dataset[0]
    total += count(name, data.edge_index, data.num_nodes,
                   'Planetoid, NormalizeFeatures')

# The study's Actor (study/study.py):
dataset = Actor(osp.join(args.data_root, 'Actor'),
                transform=T.NormalizeFeatures())
data = dataset[0]
total += count('Actor', data.edge_index, data.num_nodes,
               'Actor, NormalizeFeatures')

# Table 1 with the official loader (compare_official.py), whose largest
# connected component is used unless `not_lcc` is set; the edges are then
# flipped, which does not change duplicates:
import official_compat  # noqa: E402

official_compat.install(osp.expanduser(args.official_src))
from best_params import best_params_dict  # noqa: E402
from data import get_dataset  # noqa: E402

for name in ['Cora', 'Citeseer', 'Pubmed', 'Computers', 'Photo',
             'CoauthorCS']:
    opt = dict(best_params_dict[name])
    opt.update(kuramoto=1, is_webKB=False, split_rate=20, beltrami=False)
    data = get_dataset(opt, osp.join(args.data_root, 'official'),
                       opt['not_lcc']).data
    total += count(f'{name} (official)', data.edge_index, data.num_nodes,
                   f'official get_dataset, not_lcc={opt["not_lcc"]}')

# Table 7, WebKB and ogbn-arxiv (other_datasets.py):
from other_datasets import load_dataset  # noqa: E402

for name in ['texas', 'wisconsin', 'cornell', 'roman-empire',
             'amazon-ratings', 'ogbn-arxiv']:
    data = load_dataset(name, args.data_root, torch.device('cpu'))[0]
    total += count(name, data.edge_index, data.num_nodes,
                   'other_datasets.load_dataset')

# KarateClub, as system_identification.py loads it (parts b and c feed its
# edge_index to KuramotoConv):
data = KarateClub()[0]
total += count('KarateClub', data.edge_index, data.num_nodes,
               'KarateClub, system_identification.py')

print('Not loaded here: the synthetic graphs of trajectory_prediction.py and '
      "system_identification.py part (a) come from PyG's erdos_renyi_graph "
      'and stochastic_blockmodel_graph, which create each pair at most once; '
      'batch_graph offsets the copies, which stay disjoint; and '
      "sparse_memory_check.py's random_graph removes duplicates with "
      'torch.unique (and only measures memory).')
print(f'DUPLICATE EDGES: {total}')
sys.exit(0)
