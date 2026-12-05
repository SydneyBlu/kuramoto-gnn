"""Measures why KuramotoGNN with CSR input runs out of GPU memory on ogbn-arxiv.

Part A measures the peak memory of one sparse-dense product and its backward
pass on random graphs with ogbn-arxiv's mean degree, for growing N, with CSR
and COO matrices whose values require gradients, with gradients w.r.t. the
dense input only, with an edge-wise product, and with a CSR product whose
value gradient is a sampled dense-dense product (SDDMM,
`torch.sparse.sampled_addmm`). If PyTorch forms the gradient w.r.t. the
sparse values as a dense N x N matrix, the peak grows as N^2 (about 107 GiB
at N = 169343).
Part B runs one training step of `kuramoto_official` and `kuramoto` on
ogbn-arxiv (T = 8, adjoint, CSR input) and prints the traceback of any OOM,
with anomaly mode on so that the forward op of a failing backward is shown.

Usage (needs a CUDA GPU and `ogb`; from this directory):
    python sparse_memory_check.py <data root>
"""
import json
import sys
import time
import traceback

import torch

dev = torch.device('cuda')
props = torch.cuda.get_device_properties(0)
print(json.dumps(dict(torch=torch.__version__, gpu=props.name,
                      gpu_gib=round(props.total_memory / 2**30, 1))),
      flush=True)
F = 192  # mean-field input [sin(X) || cos(X) || X] with 64 hidden channels
DEG = 2484941 / 169343  # ogbn-arxiv, undirected, with self-loops


def measure(label, fn, **info):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t = time.perf_counter()
    try:
        extra = fn() or {}
        torch.cuda.synchronize()
        res = dict(ok=True, peak_mib=round(
            (torch.cuda.max_memory_allocated() - base) / 2**20, 1),
                   sec=round(time.perf_counter() - t, 3), **extra)
    except torch.cuda.OutOfMemoryError as e:
        res = dict(ok=False, error=str(e).split('\n')[0][:300])
    except Exception as e:  # A failing candidate must not stop the rest.
        res = dict(ok=False, error=f'{type(e).__name__}: {e}'[:300])
    print(json.dumps(dict(label=label, **info, **res)), flush=True)
    torch.cuda.empty_cache()
    return res


def random_graph(N, seed=0):
    g = torch.Generator().manual_seed(seed)
    E = int(DEG * N)
    key = torch.unique(torch.randint(0, N * N, (E, ), generator=g))
    row, col = key // N, key % N
    crow = torch.zeros(N + 1, dtype=torch.long)
    crow[1:] = torch.bincount(row, minlength=N).cumsum(0)
    return crow.to(dev), col.to(dev), row.to(dev)


class SDDMMSpMM(torch.autograd.Function):
    """Candidate fix: CSR product whose value gradient is an SDDMM."""
    @staticmethod
    def forward(ctx, crow, col, row, values, h, N):
        A = torch.sparse_csr_tensor(crow, col, values, size=(N, N))
        ctx.save_for_backward(crow, col, row, values, h)
        ctx.N = N
        return torch.sparse.mm(A, h)

    @staticmethod
    def backward(ctx, grad):
        crow, col, row, values, h = ctx.saved_tensors
        N = ctx.N
        grad_values = grad_h = None
        if ctx.needs_input_grad[3]:
            pattern = torch.sparse_csr_tensor(crow, col, torch.zeros_like(values),
                                              size=(N, N))
            grad_values = torch.sparse.sampled_addmm(pattern, grad, h.t(),
                                                     beta=0.0).values()
        if ctx.needs_input_grad[4]:
            # A^T grad, with A^T as a COO matrix (transposed indices):
            At = torch.sparse_coo_tensor(torch.stack([col, row]), values,
                                         size=(N, N))
            grad_h = torch.sparse.mm(At, grad)
        return None, None, None, grad_values, grad_h, None


def part_a():
    for N in (19717, 50000, 100000, 169343):
        crow, col, row = random_graph(N)
        E = col.numel()
        info = dict(N=N, E=E, F=F)
        vals = torch.rand(E, device=dev)
        h0 = torch.randn(N, F, device=dev)

        def csr(values_grad):
            def fn():
                v = vals.clone().requires_grad_(values_grad)
                h = h0.clone().requires_grad_()
                A = torch.sparse_csr_tensor(crow, col, v, size=(N, N))
                out = torch.sparse.mm(A, h)
                name = type(out.grad_fn).__name__
                out.sum().backward()
                return dict(grad_fn=name)
            return fn

        def coo():
            v = vals.clone().requires_grad_()
            h = h0.clone().requires_grad_()
            A = torch.sparse_coo_tensor(torch.stack([row, col]), v,
                                        size=(N, N))
            torch.sparse.mm(A, h).sum().backward()

        def edgewise():
            v = vals.clone().requires_grad_()
            h = h0.clone().requires_grad_()
            out = torch.zeros(N, F, device=dev).index_add_(
                0, row, v.view(-1, 1) * h[col])
            out.sum().backward()

        def sddmm():
            v = vals.clone().requires_grad_()
            h = h0.clone().requires_grad_()
            out = SDDMMSpMM.apply(crow, col, row, v, h, N)
            out.sum().backward()
            # Check against the edge-wise gradient on a subset of edges:
            ref = h[col[:1000]].sum(-1)  # d sum(out) / d v_e = sum_f h[col_e]
            return dict(max_err=float((v.grad[:1000] - ref).abs().max()))

        measure('csr, grad to values and h', csr(True), **info)
        measure('csr, grad to h only', csr(False), **info)
        measure('coo, grad to values and h', coo, **info)
        measure('edge-wise index_add', edgewise, **info)
        measure('csr + sampled_addmm backward', sddmm, **info)
        del crow, col, row, vals, h0


def part_b():
    sys.path.insert(0, '.')
    import other_datasets as od
    from torch_geometric.utils import to_torch_csr_tensor

    data, nf, nc, _ = od.load_dataset('ogbn-arxiv', sys.argv[1], dev)
    adj = to_torch_csr_tensor(data.edge_index.flip([0]),
                              size=(data.num_nodes, data.num_nodes))
    opt = dict(od.OFFICIAL_PARAMS['ogbn-arxiv'])
    for name in ('kuramoto_official', 'kuramoto'):
        od.seed_everything(0)
        model, _ = od.make_model(name, nf, nc, opt, opt['method'],
                                 opt['step_size'], 8.0,
                                 opt['coupling_strength'], True)
        model = model.to(dev)
        info = dict(model=name, N=data.num_nodes, T=8.0)

        def evaluate():
            model.eval()
            with torch.no_grad():
                model(data.x, adj)

        state = {}

        def forward():
            model.train()
            state['loss'] = torch.nn.functional.cross_entropy(
                model(data.x, adj)[data.train_mask], data.y[data.train_mask])

        def backward():
            with torch.autograd.set_detect_anomaly(True, check_nan=False):
                state['loss'].backward()

        measure('eval forward (no grad)', evaluate, **info)
        if measure('train forward', forward, **info)['ok']:
            try:
                measure('train backward (anomaly mode)', backward, **info)
            except Exception:
                traceback.print_exc()
        # Print the traceback of the first OOM in full, once:
        if name == 'kuramoto_official':
            try:
                forward()
                state['loss'].backward()
                print('second step ok', flush=True)
            except torch.cuda.OutOfMemoryError:
                traceback.print_exc()
                print(torch.cuda.memory_summary(abbreviated=True), flush=True)
        state.clear()
        del model
        torch.cuda.empty_cache()


part_a()
part_b()
