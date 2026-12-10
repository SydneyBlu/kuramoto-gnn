"""Small numerical checks for the blog; run with the candidate PyG on PYTHONPATH."""
import hashlib
import copy
import json
import platform
import subprocess
from pathlib import Path
import torch
import torch_geometric
import torchdiffeq
from torch_geometric.contrib.nn.conv import KuramotoConv

torch.set_num_threads(1)
torch.manual_seed(224)
x = (0.3 * torch.randn(5, 4, dtype=torch.float64)).requires_grad_()
e = torch.tensor([[0,1,2,3,4,0,2,4], [1,2,3,4,0,2,0,2]])
base = KuramotoConv(4, time=0.8, step_size=0.1, heads=2,
                    add_self_loops=False).double()
# Independent dense evaluation of the default attention and vector field.
q = base.lin_query(x).view(5,2,2)
k = base.lin_key(x).view(5,2,2)
scores = (q[e[1]] * k[e[0]]).sum(-1) / (2 ** 0.5)
alpha = torch.zeros_like(scores)
for i in range(5):
    mask = e[1] == i
    alpha[mask] = scores[mask].softmax(dim=0)
a = torch.zeros(5,5,dtype=x.dtype).index_put((e[1],e[0]),alpha.mean(-1))
def rhs(z):
    return x + (a[:,:,None] * torch.sin(z[None,:,:]-z[:,None,:])).sum(1)
def dense_rk4(h):
    z=x
    for _ in range(round(0.8/h)):
        k1=rhs(z); k2=rhs(z+h*k1/3)
        k3=rhs(z+h*(k2-k1/3)); k4=rhs(z+h*(k1-k2+k3))
        z=z+h*(k1+3*k2+3*k3+k4)/8
    return z
out = base(x,e)
dense_error = (out-dense_rk4(.1)).abs().max().item()
adj=torch.sparse_coo_tensor(e.flip(0),torch.ones(e.size(1),dtype=x.dtype),(5,5)).coalesce().to_sparse_csr()
sparse_error=(out-base(x,adj)).abs().max().item()
# Adaptive direct/adjoint gradients include the shared x -> attention path.
direct=copy.deepcopy(base); direct.method='dopri5'; direct.solver_kwargs={'rtol':1e-10,'atol':1e-12}
adjoint=copy.deepcopy(direct); adjoint.adjoint=True
xd=x.detach().clone().requires_grad_(); xa=x.detach().clone().requires_grad_()
gd=torch.autograd.grad(direct(xd,e).square().sum(),(xd,*direct.parameters()))
ga=torch.autograd.grad(adjoint(xa,e).square().sum(),(xa,*adjoint.parameters()))
grad_error=max((l-r).abs().max().item() for l,r in zip(gd,ga))
with torch.no_grad():
    ref=dense_rk4(.00625)
    steps={}
    for h in [.2,.1,.05]:
        m=copy.deepcopy(base);m.step_size=h
        steps[str(h)]=(m(x,e)-ref).abs().max().item()
assert dense_error < 1e-12
assert sparse_error < 1e-12
assert grad_error < 1e-8
assert steps['0.2'] > steps['0.1'] > steps['0.05']
root=Path(torch_geometric.__file__).resolve().parent.parent
manifest_file=root/'SOURCE_REVISION.json'
if manifest_file.exists():
    manifest=json.loads(manifest_file.read_text())
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
    revision=manifest['revision']
else:
    from importlib.metadata import distribution
    direct_url = json.loads(distribution('torch_geometric').read_text('direct_url.json') or '{}')
    revision = direct_url.get('vcs_info', {}).get('commit_id')
    if revision is None:
        revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
result=dict(code_revision=revision,
    python=platform.python_version(),torch=torch.__version__,torch_geometric=torch_geometric.__version__,
    torchdiffeq=torchdiffeq.__version__,device='CPU',dtype='float64',seed=224,nodes=5,edges=8,channels=4,
    time=.8,coupling=1.,dense_max_abs_error=dense_error,sparse_max_abs_error=sparse_error,
    adjoint_max_abs_gradient_error=grad_error,rk4_errors_vs_h_0_00625=steps,
    tolerances=dict(dense=1e-12,sparse=1e-12,adjoint=1e-8))
Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
