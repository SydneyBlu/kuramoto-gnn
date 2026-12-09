"""Shared helpers for the KuramotoGNN experiments on Planetoid public splits.

All experiments follow the protocol of Figure 5 of the blog post (see
`public_split.py`): row-normalized features, the fixed public split, 200
epochs of Adam (lr 0.01, weight decay 5e-4), and test accuracy at the first
epoch with the best validation accuracy.
"""
import copy
import os.path as osp
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import torch_geometric.transforms as T
from torch_geometric.contrib.nn.conv import KuramotoConv
from torch_geometric.contrib.nn.models import KuramotoGNN
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import AntiSymmetricConv, GCN2Conv, GCNConv
from torch_geometric.utils import degree, spmm

ROOT = osp.join(osp.dirname(osp.realpath(__file__)), '..', '..')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_planetoid(name, device):
    r"""Returns the Planetoid dataset :obj:`name`, the graph on :obj:`device`,
    and its sparse CSR adjacency matrix in PyG's transposed layout."""
    path = osp.join(ROOT, 'data', 'Planetoid')
    dataset = Planetoid(path, name, transform=T.NormalizeFeatures())
    data = dataset[0].to(device)
    to_sparse = T.ToSparseTensor(remove_edge_index=False,
                                 layout=torch.sparse_csr)
    adj_t = to_sparse(data.clone()).adj_t
    return dataset, data, adj_t


def load_cora(device):
    r"""Returns Cora, the graph on :obj:`device`, and its sparse CSR
    adjacency matrix in PyG's transposed layout."""
    return load_planetoid('Cora', device)


OMEGA_MODES = ('x0', 'zero', 'shared', 'permuted')


class KuramotoNet(KuramotoGNN):
    r""":class:`KuramotoGNN` that also returns the decoder input and supports
    configurable natural frequencies :obj:`omega_mode` (:obj:`'x0'`,
    :obj:`'zero'`, :obj:`'shared'`, or :obj:`'permuted'`)."""
    def __init__(self, *args, zero_omega=False, omega_mode=None, **kwargs):
        if omega_mode is None:
            omega_mode = 'zero' if zero_omega else 'x0'
        elif omega_mode not in OMEGA_MODES:
            raise ValueError(f"Unknown omega_mode {omega_mode!r}; "
                             f"expected one of {OMEGA_MODES}.")
        elif zero_omega and omega_mode != 'zero':
            raise ValueError(f"Cannot combine zero_omega=True with "
                             f"omega_mode={omega_mode!r}.")
        super().__init__(*args, **kwargs)
        self.omega_mode = omega_mode
        self.zero_omega = omega_mode == 'zero'
        self.register_buffer('_perm', None, persistent=False)

    def phases(self, x, adj):
        x = self.encoder(x)
        if self.omega_mode == 'x0':
            omega = None
        elif self.omega_mode == 'zero':
            omega = torch.zeros_like(x)
        elif self.omega_mode == 'shared':
            omega = x.mean(dim=0, keepdim=True).expand_as(x)
        else:  # 'permuted'
            if self._perm is None or self._perm.size(0) != x.size(0):
                gen = torch.Generator(device='cpu').manual_seed(0)
                self._perm = torch.randperm(
                    x.size(0), generator=gen, device='cpu').to(x.device)
            elif self._perm.device != x.device:
                self._perm = self._perm.to(x.device)
            omega = x[self._perm]
        return x, omega

    def forward(self, x, adj):
        x = F.dropout(x, p=self.input_dropout, training=self.training)
        x, omega = self.phases(x, adj)
        h = self.conv(x, adj, omega=omega)
        h = h if self.act is None else self.act(h)
        x = F.dropout(h, p=self.dropout, training=self.training)
        return self.decoder(x), h


def make_kuramoto(dataset, time=8.0, zero_omega=False, omega_mode=None,
                  **kwargs):
    r"""The configuration of blog Figure 5 (that of `examples/contrib`)."""
    options = dict(coupling=1.0, input_dropout=0.5, dropout=0.5,
                   method='rk4', step_size=1.0, heads=8)
    options.update(kwargs)
    return KuramotoNet(dataset.num_features, 64, dataset.num_classes,
                       time=time, zero_omega=zero_omega, omega_mode=omega_mode,
                       **options)


class DiffusionConv(KuramotoConv):
    r""":class:`KuramotoConv` with the coupling :math:`\sin(x_j - x_i)`
    replaced by :math:`x_j - x_i`, *i.e.*, graph diffusion with the same
    attention coefficients and solver (GRAND-l, Chamberlain et al., 2021).
    """
    def message(self, x_i, x_j, h_j, edge_weight):
        out = x_j - x_i
        return out if edge_weight is None else edge_weight.view(-1, 1) * out

    def message_and_aggregate(self, adj_t, x, h):
        out = spmm(adj_t, torch.cat([x, torch.ones_like(x[:, :1])], dim=-1))
        return out[:, :-1] - out[:, -1:] * x  # A x - deg(A) x.


def make_diffusion(dataset, time=8.0, omega_mode='zero', **kwargs):
    r""":obj:`make_kuramoto` with the coupling of :class:`DiffusionConv` and
    natural frequencies / source term controlled by :obj:`omega_mode`
    (default :obj:`'zero'`, pure diffusion; :obj:`'x0'` adds the source term
    :math:`\mathbf{X}(0)`), all other settings unchanged."""
    model = make_kuramoto(dataset, time=time, omega_mode=omega_mode, **kwargs)
    conv = model.conv
    assert not conv.mean_field
    model.conv = DiffusionConv(
        conv.in_channels, coupling=conv.coupling, time=conv.time,
        method=conv.method, step_size=conv.step_size,
        attention=conv.attention, heads=conv.heads,
        attention_channels=conv.attention_channels,
        normalization=conv.normalization,
        normalize_over=conv.normalize_over,
        detach_omega=conv.detach_omega, add_self_loops=conv.add_self_loops,
        adjoint=conv.adjoint, solver_kwargs=conv.solver_kwargs)
    return model


class DeepGCN(torch.nn.Module):
    r"""GCN with :obj:`num_layers` layers and dropout 0.5 before each."""
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers):
        super().__init__()
        dims = [in_channels] + [hidden_channels] * (num_layers - 1)
        dims.append(out_channels)
        self.convs = torch.nn.ModuleList(
            GCNConv(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.5, training=self.training)
        h = x
        for conv in self.convs[:-1]:
            h = conv(x, edge_index).relu()
            x = F.dropout(h, p=0.5, training=self.training)
        return self.convs[-1](x, edge_index), h


class AntiSymmetricNet(torch.nn.Module):
    r""":class:`AntiSymmetricConv` between a linear encoder and decoder, with
    dropout 0.5 on the input and on the decoder input."""
    def __init__(self, in_channels, hidden_channels, out_channels, num_iters,
                 dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.encoder = torch.nn.Linear(in_channels, hidden_channels)
        self.conv = AntiSymmetricConv(hidden_channels, num_iters=num_iters)
        self.decoder = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.encoder(x)
        h = self.conv(x, edge_index)
        x = F.dropout(h, p=self.dropout, training=self.training)
        return self.decoder(x), h


class GCNIINet(torch.nn.Module):
    r"""GCNII with :obj:`num_layers` :class:`GCN2Conv` layers between linear
    input and output layers, as in :obj:`examples/gcn2_cora.py`."""
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers,
                 alpha=0.1, theta=0.5, shared_weights=True, dropout=0.5):
        super().__init__()
        # `examples/gcn2_cora.py` tunes dropout (0.6), epochs (1000), and
        # separate weight decays (0.01 on convs, 5e-4 on linear layers); here
        # we use the shared protocol (dropout 0.5, 200 epochs, weight decay
        # 5e-4 on all parameters) so all models are trained alike.
        self.dropout = dropout
        self.lins = torch.nn.ModuleList([
            torch.nn.Linear(in_channels, hidden_channels),
            torch.nn.Linear(hidden_channels, out_channels),
        ])
        self.convs = torch.nn.ModuleList([
            GCN2Conv(hidden_channels, alpha=alpha, theta=theta,
                     layer=layer + 1, shared_weights=shared_weights,
                     normalize=True) for layer in range(num_layers)
        ])

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = x_0 = self.lins[0](x).relu()
        for conv in self.convs:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, x_0, edge_index).relu()
        h = x
        x = F.dropout(h, p=self.dropout, training=self.training)
        return self.lins[1](x), h


@torch.no_grad()
def smoothness(h, edge_index):
    r"""Over-smoothing measures of node representations :obj:`h`.

    * :obj:`dirichlet`: the Rayleigh quotient
      :math:`\mathrm{tr}(\mathbf{H}^{\top} \tilde{\mathbf{L}} \mathbf{H}) /
      \Vert \mathbf{H} \Vert_F^2` of the symmetrically normalized Laplacian
      with self-loops (as used by GCN), in :math:`[0, 2)`. It is zero if all
      degree-scaled representations are equal.
    * :obj:`mad`: the mean cosine distance over all pairs of nodes with
      non-zero representations (Chen et al., AAAI 2020).
    * :obj:`zero_rows`: the fraction of nodes whose representation is zero.
    """
    h = h.double()
    num_nodes = h.size(0)
    row, col = edge_index
    deg = degree(row, num_nodes, dtype=h.dtype) + 1.0
    hs = h / deg.sqrt().view(-1, 1)
    energy = ((hs[row] - hs[col])**2).sum() / 2  # Edges are undirected.
    dirichlet = (energy / (h**2).sum().clamp_min(1e-300)).item()
    nonzero = h.norm(dim=-1) > 0
    k = int(nonzero.sum())
    mad = float('nan')
    if k > 1:
        u = F.normalize(h[nonzero], dim=-1)
        # For unit vectors, sum_{i != j} u_i . u_j = ||sum_i u_i||^2 - k,
        # which avoids materializing the k x k similarity matrix.
        sim = u.sum(dim=0).square().sum() - k
        mad = 1.0 - (sim / (k * (k - 1))).item()
    return dict(dirichlet=dirichlet, mad=mad, zero_rows=1.0 - k / num_nodes)


def train_eval(model, data, adj, epochs=200, lr=0.01, weight_decay=5e-4,
               edge_index=None, restore_best=False):
    r"""Trains :obj:`model` (returning :obj:`(logits, representation)`) and
    returns accuracies, eval-mode training cross-entropy
    (:obj:`train_loss_eval`), and over-smoothing measures at the best epoch.
    If :obj:`restore_best=True`, :obj:`model` ends with the weights of that
    epoch instead of those of the last epoch."""
    edge_index = data.edge_index if edge_index is None else edge_index
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    best_val_acc, best, best_state, times = 0.0, None, None, []
    masks = [data.train_mask, data.val_mask, data.test_mask]
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        out, _ = model(data.x, adj)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            out, h = model(data.x, adj)
        pred = out.argmax(dim=-1)
        accs = [(pred[m] == data.y[m]).float().mean().item() for m in masks]
        if data.x.is_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        if best is None or accs[1] > best_val_acc:
            best_val_acc = accs[1]
            train_loss_eval = float(
                F.cross_entropy(out[data.train_mask], data.y[data.train_mask]))
            best = dict(epoch=epoch, train=accs[0], val=accs[1],
                        test=accs[2], train_loss_eval=train_loss_eval,
                        **smoothness(h, edge_index))
            if restore_best:
                best_state = copy.deepcopy(model.state_dict())
    if restore_best:
        model.load_state_dict(best_state)
    best['final_loss'] = float(loss)
    best['time_per_epoch'] = float(np.median(times))
    return best
