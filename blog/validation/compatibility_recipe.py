"""Construct the checked released-code Cora model configuration.

Install the PR branch (kuramoto-gnn) of PyG plus torchdiffeq first. Run this file
for a small directed-graph forward/backward smoke test; import make_model
for Cora. The model settings follow compare_official.py and the authors'
Cora best_params.py with the historical T=8, K=0.9, hidden_dim=16 overrides.
This is a configuration recipe, not a rerun of the shared-weight comparison
or the 10-split accuracy experiment. For those, use the linked benchmark
README and compare_official.py on branch kuramoto-gnn-comparison:
https://github.com/SydneyBlu/kuramoto-gnn/tree/kuramoto-gnn-comparison/benchmark/kuramoto_gnn

That benchmark also uses the largest connected component and 20 training
labels per class; the tutorial's public Planetoid split is not interchangeable.
For exact shared-weight comparison, copy encoder, decoder, query AND key
state_dicts (including biases) from the official model. Setting the two weight
matrices to 1e-5 alone does not make independently initialized models equal.
"""
import torch
from torch_geometric.contrib.nn.models import KuramotoGNN


def make_model(in_channels=1433, out_channels=7):
    tol_scale = 821.9773048827274
    model = KuramotoGNN(
        in_channels=in_channels, hidden_channels=16,
        out_channels=out_channels, time=8.0, coupling=0.9,
        input_dropout=0.5, dropout=0.046878964627763316,
        heads=8, attention_channels=128, add_self_loops=True,
        mean_field=True, normalization='squareplus',
        normalize_over='source', detach_omega=True, clamp=True,
        method='dopri5', adjoint=False,
        solver_kwargs={'rtol': tol_scale * 1e-9,
                       'atol': tol_scale * 1e-7},
    )
    # Official initialization changes weights, not the Linear biases.
    torch.nn.init.constant_(model.conv.lin_query.weight, 1e-5)
    torch.nn.init.constant_(model.conv.lin_key.weight, 1e-5)
    return model


def official_direction(edge_index):
    # The released implementation aggregates in the opposite direction to
    # PyG's source_to_target convention. On undirected Cora this is immaterial.
    return edge_index.flip(0)


if __name__ == '__main__':
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = make_model(in_channels=3, out_channels=2).eval()
    x = torch.rand(5, 3)
    edges = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])
    logits = model(x, official_direction(edges))
    assert logits.shape == (5, 2) and torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())
    print('Compatibility configuration: finite [5, 2] logits and gradients.')
