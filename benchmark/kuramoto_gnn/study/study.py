"""Experiment harness CLI for the KuramotoGNN pre-registered study.

Subcommands:
    plan: Emit JSON-lines task definitions for a study phase.
    run: Execute a shard of tasks sequentially with resumability.
    cost: Measure runtime, peak memory, parameters, and propagations.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gc
import hashlib
import json
import math
import os.path as osp
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import torch_geometric
import torch_geometric.transforms as T
from torch_geometric.data import Data
from torch_geometric.datasets import Actor, Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.utils import remove_self_loops, to_undirected

STUDY_DIR = osp.dirname(osp.realpath(__file__))
BENCH_DIR = osp.dirname(STUDY_DIR)
for _path in (STUDY_DIR, BENCH_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from common import (  # noqa: E402
    ROOT,
    get_device,
    make_kuramoto,
    seed_everything,
    smoothness,
)
from metrics import (  # noqa: E402
    dirichlet_ratio,
    edge_homophily,
    fisher_ratio,
    relative_spread,
    undirected_unique_edges,
)

PHASES = ("pilot", "tune", "final", "ksweep")
DATASETS = ("cora", "actor", "synthetic")
GCN_DEPTHS = (2, 4, 8, 16)
KURAMOTO_TIMES = (4.0, 8.0, 16.0, 32.0)
STEP_VARIANTS = ((8.0, 0.5), (32.0, 0.5))
KSWEEP_COUPLINGS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
KSWEEP_TIME = 8.0
TUNING_GRID = tuple(
    (lr, wd, dropout)
    for lr in (0.01, 0.005)
    for wd in (5e-4, 5e-5)
    for dropout in (0.2, 0.5)
)
PILOT_HP = (0.01, 5e-4, 0.5)
HIDDEN_CHANNELS = 64
HEADS = 8
DEFAULT_MAX_EPOCHS = 1000
DEFAULT_PATIENCE = 200
_LAYER_COMMIT_WARNED = False


def config_name(rec):
    """Return the canonical configuration name for a task or record."""
    model = rec["model"]
    if model == "mlp":
        return "mlp"
    if model == "gcn":
        return f"gcn-{int(rec['depth'])}"
    t_str = f"{float(rec['time']):g}"
    if model == "k0":
        return f"k0-{t_str}"
    if model == "kuramoto":
        step = float(rec["step_size"])
        if math.isclose(step, 1.0):
            return f"kuramoto-{t_str}"
        return f"kuramoto-{t_str}-s{step:g}"
    raise ValueError(f"Unknown model: {model}")


def base_configs():
    """Return the 13 tuned configuration dicts per dataset."""
    cfgs = [
        dict(model="mlp", depth=None, time=None, step_size=None, coupling=None)
    ]
    for depth in GCN_DEPTHS:
        cfgs.append(
            dict(
                model="gcn",
                depth=depth,
                time=None,
                step_size=None,
                coupling=None,
            )
        )
    for time_val in KURAMOTO_TIMES:
        cfgs.append(
            dict(
                model="kuramoto",
                depth=None,
                time=time_val,
                step_size=1.0,
                coupling=1.0,
            )
        )
    for time_val in KURAMOTO_TIMES:
        cfgs.append(
            dict(
                model="k0",
                depth=None,
                time=time_val,
                step_size=1.0,
                coupling=0.0,
            )
        )
    return cfgs


def final_configs():
    """Return all 15 final configuration dicts per dataset."""
    cfgs = base_configs()
    for time_val, step in STEP_VARIANTS:
        cfgs.append(
            dict(
                model="kuramoto",
                depth=None,
                time=time_val,
                step_size=step,
                coupling=1.0,
            )
        )
    return cfgs


def _norm_int(val):
    return None if val is None else int(val)


def _norm_float(val):
    return None if val is None else float(val)


def task_key(rec):
    """Return the deduplication key for resumable execution."""
    return (
        str(rec["phase"]),
        str(rec["dataset"]),
        str(rec["model"]),
        _norm_int(rec.get("depth")),
        _norm_float(rec.get("time")),
        _norm_float(rec.get("step_size")),
        _norm_float(rec.get("coupling")),
        float(rec["lr"]),
        float(rec["wd"]),
        float(rec["dropout"]),
        int(rec["run"]),
        int(rec["seed"]),
        int(rec["split"]),
        int(rec.get("max_epochs", DEFAULT_MAX_EPOCHS)),
        int(rec.get("patience", DEFAULT_PATIENCE)),
    )


def _lookup_selected_hp(selected, dataset, cfg):
    """Look up selected hyperparameters for ``cfg`` on ``dataset``."""
    ds_sel = selected.get(dataset)
    if ds_sel is None:
        raise KeyError(f"Dataset '{dataset}' not found in selected file")
    name = config_name(cfg)
    if cfg["model"] == "kuramoto" and not math.isclose(
        float(cfg["step_size"]), 1.0
    ):
        name = f"kuramoto-{float(cfg['time']):g}"
    if name not in ds_sel:
        raise KeyError(
            f"Configuration '{name}' for dataset '{dataset}' not found in "
            f"selected file"
        )
    hp = ds_sel[name]
    return float(hp["lr"]), float(hp["wd"]), float(hp["dropout"])


def build_plan(phase, dataset, selected_path=None):
    """Build the ordered list of task dicts for ``phase`` and ``dataset``."""
    tasks = []
    budget = dict(
        max_epochs=DEFAULT_MAX_EPOCHS,
        patience=DEFAULT_PATIENCE,
    )
    if phase == "pilot":
        lr, wd, dropout = PILOT_HP
        for cfg in final_configs():
            tasks.append(
                dict(
                    phase=phase,
                    dataset=dataset,
                    **cfg,
                    lr=lr,
                    wd=wd,
                    dropout=dropout,
                    run=0,
                    seed=0,
                    split=0,
                    **budget,
                )
            )
        return tasks

    if phase == "tune":
        for cfg in base_configs():
            for lr, wd, dropout in TUNING_GRID:
                for run in range(3):
                    split = run if dataset == "actor" else 0
                    tasks.append(
                        dict(
                            phase=phase,
                            dataset=dataset,
                            **cfg,
                            lr=lr,
                            wd=wd,
                            dropout=dropout,
                            run=run,
                            seed=100 + run,
                            split=split,
                            **budget,
                        )
                    )
        return tasks

    if selected_path is None:
        raise ValueError(f"--selected is required for phase '{phase}'")
    with open(selected_path) as f:
        selected = json.load(f)

    if phase == "final":
        for cfg in final_configs():
            lr, wd, dropout = _lookup_selected_hp(selected, dataset, cfg)
            for run in range(10):
                split = run if dataset == "actor" else 0
                tasks.append(
                    dict(
                        phase=phase,
                        dataset=dataset,
                        **cfg,
                        lr=lr,
                        wd=wd,
                        dropout=dropout,
                        run=run,
                        seed=run,
                        split=split,
                        **budget,
                    )
                )
        return tasks

    if phase == "ksweep":
        ref_cfg = dict(
            model="kuramoto",
            depth=None,
            time=KSWEEP_TIME,
            step_size=1.0,
            coupling=1.0,
        )
        lr, wd, dropout = _lookup_selected_hp(selected, dataset, ref_cfg)
        for coupling in KSWEEP_COUPLINGS:
            for run in range(3):
                split = run if dataset == "actor" else 0
                tasks.append(
                    dict(
                        phase=phase,
                        dataset=dataset,
                        model="kuramoto",
                        depth=None,
                        time=KSWEEP_TIME,
                        step_size=1.0,
                        coupling=coupling,
                        lr=lr,
                        wd=wd,
                        dropout=dropout,
                        run=run,
                        seed=100 + run,
                        split=split,
                        **budget,
                    )
                )
        return tasks

    raise ValueError(f"Unsupported phase: {phase}")


class StudyMLP(torch.nn.Module):
    """Two-layer MLP returning ``(logits, h)`` per PROTOCOL Section 4."""

    def __init__(self, in_channels, hidden_channels, out_channels, dropout):
        super().__init__()
        self.dropout = dropout
        self.lin1 = torch.nn.Linear(in_channels, hidden_channels)
        self.lin2 = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index=None):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(x))
        out = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(out), h


class StudyGCN(torch.nn.Module):
    """L-layer GCN with ReLU after each layer and a Linear head."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers,
        dropout,
    ):
        super().__init__()
        self.dropout = dropout
        convs = [GCNConv(in_channels, hidden_channels)]
        for _ in range(num_layers - 1):
            convs.append(GCNConv(hidden_channels, hidden_channels))
        self.convs = torch.nn.ModuleList(convs)
        self.head = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        h = x
        for conv in self.convs:
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = F.relu(conv(h, edge_index))
        out = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(out), h


def build_model(task, num_features, num_classes):
    """Instantiate one of the study models from a task dict."""
    model_name = task["model"]
    dropout = float(task["dropout"])
    if model_name == "mlp":
        return StudyMLP(num_features, HIDDEN_CHANNELS, num_classes, dropout)
    if model_name == "gcn":
        return StudyGCN(
            num_features,
            HIDDEN_CHANNELS,
            num_classes,
            int(task["depth"]),
            dropout,
        )
    if model_name in ("kuramoto", "k0"):
        coupling = 0.0 if model_name == "k0" else float(task["coupling"])
        ds_info = SimpleNamespace(
            num_features=num_features, num_classes=num_classes
        )
        return make_kuramoto(
            ds_info,
            coupling=coupling,
            time=float(task["time"]),
            step_size=float(task["step_size"]),
            input_dropout=dropout,
            dropout=dropout,
            heads=HEADS,
            method="rk4",
        )
    raise ValueError(f"Unknown model type: {model_name}")


def _make_synthetic_data():
    """Create a small deterministic 60-node synthetic graph for smoke tests."""
    num_nodes, num_features, num_classes = 60, 16, 3
    gen = torch.Generator().manual_seed(0)
    y = torch.arange(num_nodes) % num_classes
    centers = torch.randn((num_classes, num_features), generator=gen) * 0.5
    noise = torch.randn((num_nodes, num_features), generator=gen) * 0.5
    x = (centers[y] + noise).abs()
    src = torch.randint(0, num_nodes, (180,), generator=gen)
    dst = torch.randint(0, num_nodes, (180,), generator=gen)
    edge_index = torch.stack([src, dst], dim=0)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    for c in range(num_classes):
        idx = torch.where(y == c)[0]
        train_mask[idx[:10]] = True
        val_mask[idx[10:15]] = True
        test_mask[idx[15:20]] = True

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    data = T.NormalizeFeatures()(data)
    return data, num_features, num_classes


def load_dataset(name, device):
    """Load and preprocess ``cora``, ``actor``, or ``synthetic``."""
    if name == "cora":
        path = osp.join(ROOT, "data", "Planetoid")
        dataset = Planetoid(path, "Cora", transform=T.NormalizeFeatures())
        data = dataset[0]
        num_features = int(dataset.num_features)
        num_classes = int(dataset.num_classes)
    elif name == "actor":
        path = osp.join(ROOT, "data", "Actor")
        dataset = Actor(path, transform=T.NormalizeFeatures())
        data = dataset[0]
        num_features = int(dataset.num_features)
        num_classes = int(dataset.num_classes)
    elif name == "synthetic":
        data, num_features, num_classes = _make_synthetic_data()
    else:
        raise ValueError(f"Unknown dataset: {name}")

    edge_index, _ = remove_self_loops(data.edge_index)
    data.edge_index = to_undirected(edge_index, num_nodes=data.num_nodes)
    edges_np = undirected_unique_edges(data.edge_index.cpu().numpy())
    y_np = data.y.cpu().numpy()
    homophily = edge_homophily(edges_np, y_np)
    data = data.to(device)
    return data, num_features, num_classes, edges_np, y_np, homophily


def get_split_masks(data, split):
    """Return 1D train, val, and test boolean masks for ``split``."""
    if data.train_mask.dim() == 2:
        col = int(split) % data.train_mask.size(1)
        return (
            data.train_mask[:, col],
            data.val_mask[:, col],
            data.test_mask[:, col],
        )
    return data.train_mask, data.val_mask, data.test_mask


def count_parameters(model):
    """Return total learnable parameter count."""
    return sum(p.numel() for p in model.parameters())


def count_params_with_grad(model):
    """Count parameters receiving a nonzero gradient after backward."""
    total = 0
    for p in model.parameters():
        if p.grad is not None and bool(torch.any(p.grad != 0)):
            total += p.numel()
    return total


def count_propagations(model, data):
    """Count sparse propagation calls during one eval forward pass."""
    if isinstance(model, StudyMLP):
        return 0
    if isinstance(model, StudyGCN):
        count = 0

        def _hook(_mod, _inp, _out):
            nonlocal count
            count += 1

        handles = [c.register_forward_hook(_hook) for c in model.convs]
        try:
            model.eval()
            with torch.no_grad():
                model(data.x, data.edge_index)
        finally:
            for handle in handles:
                handle.remove()
        return count
    orig = model.conv._coupling
    count = 0

    def _counted_coupling(x, adj, edge_weight):
        nonlocal count
        count += 1
        return orig(x, adj, edge_weight)

    model.conv._coupling = _counted_coupling
    try:
        model.eval()
        with torch.no_grad():
            model(data.x, data.edge_index)
    finally:
        model.conv._coupling = orig
    return count


def get_harness_commit():
    """Return current git HEAD hash or STUDY_COMMIT environment variable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=STUDY_DIR,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return os.environ.get("STUDY_COMMIT")


def get_protocol_sha256():
    """Return the SHA-256 hex digest of PROTOCOL.md."""
    proto_path = osp.join(STUDY_DIR, "PROTOCOL.md")
    with open(proto_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def get_device_name(device):
    """Return human-readable device name."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "cpu"


def set_determinism(seed):
    """Configure deterministic execution and random seeds."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    seed_everything(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_single_task(
    task, ds_bundle, num_features, num_classes, device, meta
):
    """Execute one training and evaluation run and return its record dict."""
    data, edges_np, y_np, homophily = ds_bundle
    split = int(task["split"])
    seed = int(task["seed"])
    max_epochs = int(task.get("max_epochs", DEFAULT_MAX_EPOCHS))
    patience = int(task.get("patience", DEFAULT_PATIENCE))
    masks = get_split_masks(data, split)
    train_mask, val_mask, test_mask = masks
    test_mask_np = test_mask.cpu().numpy()

    record = dict(task)
    record.update(
        max_epochs=max_epochs,
        patience=patience,
        epochs_run=0,
        status=None,
        error=None,
        best_epoch=None,
        train_acc=None,
        val_acc=None,
        test_acc=None,
        train_loss_eval=None,
        R=None,
        S=None,
        J=None,
        dirichlet=None,
        mad=None,
        zero_rows=None,
        params_total=None,
        params_with_grad=None,
        propagations_per_forward=None,
        wall_time_total=None,
        wall_time_to_best=None,
        homophily=homophily,
        **meta,
    )

    model = None
    optimizer = None
    epochs_run = 0
    try:
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {max_epochs}")
        if patience < 0:
            raise ValueError(f"patience must be >= 0, got {patience}")
        set_determinism(seed)
        model = build_model(task, num_features, num_classes).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(task["lr"]),
            weight_decay=float(task["wd"]),
        )
        params_total = count_parameters(model)
        params_with_grad = None

        best_val_acc = -1.0
        best_epoch = None
        best_state = None
        best_wall_time = None
        epochs_since_best = 0

        _sync_if_cuda(device)
        run_start = time.perf_counter()

        for epoch in range(1, max_epochs + 1):
            model.train()
            optimizer.zero_grad()
            out, _ = model(data.x, data.edge_index)
            loss = F.cross_entropy(out[train_mask], data.y[train_mask])
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch}: "
                    f"{float(loss)}"
                )
            loss.backward()
            if epoch == 1:
                params_with_grad = count_params_with_grad(model)
            optimizer.step()

            model.eval()
            with torch.no_grad():
                out, _ = model(data.x, data.edge_index)
            pred = out.argmax(dim=-1)
            val_acc = float(
                (pred[val_mask] == data.y[val_mask]).float().mean()
            )
            _sync_if_cuda(device)
            epochs_run = epoch
            if best_epoch is None or val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = {
                    k: v.detach().clone()
                    for k, v in model.state_dict().items()
                }
                best_wall_time = time.perf_counter() - run_start
                epochs_since_best = 0
            else:
                epochs_since_best += 1
                if patience > 0 and epochs_since_best >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            out, h = model(data.x, data.edge_index)
        if not torch.isfinite(out).all() or not torch.isfinite(h).all():
            raise FloatingPointError("Non-finite activations at checkpoint")

        train_loss_eval = float(
            F.cross_entropy(out[train_mask], data.y[train_mask])
        )
        pred = out.argmax(dim=-1)
        train_acc = float(
            (pred[train_mask] == data.y[train_mask]).float().mean()
        )
        val_acc = float((pred[val_mask] == data.y[val_mask]).float().mean())
        # Tuning runs never look at test labels (PROTOCOL Section 7):
        tuning = task["phase"] in ("tune", "ksweep")
        test_acc = (
            None
            if tuning
            else float((pred[test_mask] == data.y[test_mask]).float().mean())
        )

        h_np = h.detach().cpu().numpy().astype(np.float64)
        r_val = dirichlet_ratio(h_np, edges_np)
        s_val = relative_spread(h_np)
        j_val = (None if tuning else fisher_ratio(h_np[test_mask_np],
                                                   y_np[test_mask_np]))
        legacy = smoothness(h, data.edge_index)
        prop_count = count_propagations(model, data)
        expected_props = _expected_propagations(task)
        if prop_count != expected_props:
            raise RuntimeError(
                f"Propagation count mismatch for {config_name(task)}: "
                f"got {prop_count}, expected {expected_props}"
            )

        _sync_if_cuda(device)
        wall_time_total = time.perf_counter() - run_start

        record.update(
            status="ok",
            error=None,
            best_epoch=best_epoch,
            epochs_run=epochs_run,
            train_acc=train_acc,
            val_acc=val_acc,
            test_acc=test_acc,
            train_loss_eval=train_loss_eval,
            R=r_val,
            S=s_val,
            J=j_val,
            dirichlet=legacy["dirichlet"],
            mad=legacy["mad"],
            zero_rows=legacy["zero_rows"],
            params_total=params_total,
            params_with_grad=params_with_grad,
            propagations_per_forward=prop_count,
            wall_time_total=wall_time_total,
            wall_time_to_best=best_wall_time,
        )
    except torch.cuda.OutOfMemoryError as exc:
        record["status"] = "oom"
        record["error"] = str(exc)
        record["epochs_run"] = epochs_run
    except FloatingPointError as exc:
        record["status"] = "nan"
        record["error"] = str(exc)
        record["epochs_run"] = epochs_run
    except Exception as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["epochs_run"] = epochs_run
    finally:
        del model, optimizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return record


def parse_shard(shard_str):
    """Parse ``i/n`` (0-based shard index) into ``(i, n)``."""
    parts = shard_str.split("/")
    if len(parts) != 2:
        raise ValueError(f"Expected shard 'i/n', got '{shard_str}'")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(
            f"Invalid shard {idx}/{total}: require 0 <= i < n and n >= 1"
        )
    return idx, total


def cmd_plan(args):
    """Handle the ``plan`` subcommand."""
    tasks = build_plan(args.phase, args.dataset, args.selected)
    for task in tasks:
        print(json.dumps(task))


def _get_layer_commit():
    global _LAYER_COMMIT_WARNED
    commit = os.environ.get("LAYER_COMMIT")
    if not commit:
        if not _LAYER_COMMIT_WARNED:
            print(
                "Warning: LAYER_COMMIT is unset; recording 'unset'.",
                file=sys.stderr,
            )
            _LAYER_COMMIT_WARNED = True
        return "unset"
    return commit


def _build_meta(device):
    return dict(
        device=get_device_name(device),
        torch_version=torch.__version__,
        pyg_version=torch_geometric.__version__,
        harness_commit=get_harness_commit(),
        layer_commit=_get_layer_commit(),
        protocol_sha256=get_protocol_sha256(),
    )


def _train_step(model, optimizer, data, train_mask):
    optimizer.zero_grad()
    out, _ = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[train_mask], data.y[train_mask])
    loss.backward()
    return loss


def cmd_run(args):
    """Handle the ``run`` subcommand."""
    with open(args.tasks) as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    if args.shard is not None:
        idx, total = parse_shard(args.shard)
        tasks = [t for i, t in enumerate(tasks) if i % total == idx]

    done_keys = set()
    if osp.exists(args.out):
        with open(args.out) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    done_keys.add(task_key(rec))

    out_dir = osp.dirname(osp.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    device = get_device()
    meta = _build_meta(device)
    cache = {}

    with open(args.out, "a") as out_f:
        for task in tasks:
            task = dict(task)
            if args.epochs is not None:
                task["max_epochs"] = int(args.epochs)
            else:
                task.setdefault("max_epochs", DEFAULT_MAX_EPOCHS)
            if args.patience is not None:
                task["patience"] = int(args.patience)
            else:
                task.setdefault("patience", DEFAULT_PATIENCE)
            if task_key(task) in done_keys:
                continue
            ds_name = task["dataset"]
            if ds_name not in cache:
                data, nf, nc, edges_np, y_np, hom = load_dataset(
                    ds_name, device
                )
                cache[ds_name] = ((data, edges_np, y_np, hom), nf, nc)
            ds_bundle, nf, nc = cache[ds_name]
            rec = run_single_task(
                task, ds_bundle, nf, nc, device, meta
            )
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            if rec["status"] == "ok":
                done_keys.add(task_key(rec))


def _cost_configs_from_selected(ds_sel):
    """Build ordered configuration dicts matching ``selected[dataset]``."""
    cfgs = []
    seen = set()
    for cfg in final_configs():
        name = config_name(cfg)
        lookup = (
            f"kuramoto-{float(cfg['time']):g}"
            if cfg["model"] == "kuramoto"
            and not math.isclose(float(cfg["step_size"]), 1.0)
            else name
        )
        if lookup in ds_sel:
            cfgs.append((cfg, ds_sel[lookup]))
            seen.add(name)
    for name, hp in ds_sel.items():
        if name in seen:
            continue
        if name.startswith("gcn-"):
            cfg = dict(
                model="gcn",
                depth=int(name.split("-")[1]),
                time=None,
                step_size=None,
                coupling=None,
            )
        elif name.startswith("k0-"):
            cfg = dict(
                model="k0",
                depth=None,
                time=float(name.split("-")[1]),
                step_size=1.0,
                coupling=0.0,
            )
        elif name.startswith("kuramoto-"):
            parts = name.split("-")
            step = float(parts[2][1:]) if len(parts) > 2 else 1.0
            cfg = dict(
                model="kuramoto",
                depth=None,
                time=float(parts[1]),
                step_size=step,
                coupling=1.0,
            )
        elif name == "mlp":
            cfg = dict(
                model="mlp",
                depth=None,
                time=None,
                step_size=None,
                coupling=None,
            )
        else:
            continue
        cfgs.append((cfg, hp))
    return cfgs


def _expected_propagations(cfg):
    if cfg["model"] == "mlp":
        return 0
    if cfg["model"] == "gcn":
        return int(cfg["depth"])
    ratio = float(cfg["time"]) / float(cfg["step_size"])
    steps = max(1, math.ceil(round(ratio, 8)))
    return 4 * steps


def cmd_cost(args):
    """Handle the ``cost`` subcommand (PROTOCOL Section 6.3).

    Without ``--selected`` (in the pilot), every configuration uses the
    pilot hyperparameters. Timings use PyTorch's default kernels: the
    deterministic ones of the training runs are slower by different
    amounts for different models, which would distort the comparison.
    """
    if args.selected is None:
        lr, wd, dropout = PILOT_HP
        hp = dict(lr=lr, wd=wd, dropout=dropout)
        names = [config_name(cfg) for cfg in final_configs()]
        selected = {args.dataset: {name: dict(hp) for name in names}}
    else:
        with open(args.selected) as f:
            selected = json.load(f)
    if args.dataset not in selected:
        raise KeyError(
            f"Dataset '{args.dataset}' not found in {args.selected}"
        )

    device = get_device()
    data, nf, nc, _, _, _ = load_dataset(args.dataset, device)
    train_mask, _, _ = get_split_masks(data, 0)

    meta = _build_meta(device)

    out_dir = osp.dirname(osp.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    configs = _cost_configs_from_selected(selected[args.dataset])

    with open(args.out, "w") as out_f:
        for cfg, hp in configs:
            task = dict(
                dataset=args.dataset,
                **cfg,
                lr=float(hp["lr"]),
                wd=float(hp["wd"]),
                dropout=float(hp["dropout"]),
                seed=0,
                split=0,
            )
            rec = dict(
                **task,
                config=config_name(cfg),
                status=None,
                error=None,
                train_time_per_epoch=None,
                infer_time=None,
                train_peak_mem_mib=None,
                infer_peak_mem_mib=None,
                train_peak_abs_mib=None,
                infer_peak_abs_mib=None,
                params_total=None,
                params_with_grad=None,
                propagations_per_forward=None,
                expected_propagations=_expected_propagations(cfg),
                **meta,
            )
            model = None
            optimizer = None
            try:
                seed_everything(0)
                torch.use_deterministic_algorithms(False)
                model = build_model(task, nf, nc).to(device)
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=task["lr"], weight_decay=task["wd"]
                )
                params_total = count_parameters(model)
                params_with_grad = None

                # Training warm-up so lazy Adam states are allocated first.
                model.train()
                for idx in range(args.warmup):
                    _train_step(model, optimizer, data, train_mask)
                    if idx == 0:
                        params_with_grad = count_params_with_grad(model)
                    optimizer.step()
                _sync_if_cuda(device)

                # Peak training memory for one step, above the memory held
                # before it (parameters, optimizer state and data), and in
                # total:
                train_peak_mib = train_peak_abs = None
                if device.type == "cuda":
                    optimizer.zero_grad(set_to_none=True)
                    _sync_if_cuda(device)
                    base_mem = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    _train_step(model, optimizer, data, train_mask)
                    optimizer.step()
                    _sync_if_cuda(device)
                    peak = torch.cuda.max_memory_allocated(device)
                    train_peak_mib = (peak - base_mem) / (2 ** 20)
                    train_peak_abs = peak / (2 ** 20)

                # Median training time over `repeats` epochs.
                train_times = []
                for idx in range(args.repeats):
                    _sync_if_cuda(device)
                    t0 = time.perf_counter()
                    _train_step(model, optimizer, data, train_mask)
                    if params_with_grad is None and idx == 0:
                        params_with_grad = count_params_with_grad(model)
                    optimizer.step()
                    _sync_if_cuda(device)
                    train_times.append(time.perf_counter() - t0)

                # Release gradients and optimizer state before inference.
                optimizer.zero_grad(set_to_none=True)
                optimizer = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                # Inference warm-up and measurement.
                model.eval()
                with torch.no_grad():
                    for _ in range(args.warmup):
                        model(data.x, data.edge_index)
                    _sync_if_cuda(device)

                    infer_peak_mib = infer_peak_abs = None
                    if device.type == "cuda":
                        base_mem = torch.cuda.memory_allocated(device)
                        torch.cuda.reset_peak_memory_stats(device)
                        model(data.x, data.edge_index)
                        _sync_if_cuda(device)
                        peak = torch.cuda.max_memory_allocated(device)
                        infer_peak_mib = (peak - base_mem) / (2 ** 20)
                        infer_peak_abs = peak / (2 ** 20)

                    infer_times = []
                    for _ in range(args.repeats):
                        _sync_if_cuda(device)
                        t0 = time.perf_counter()
                        model(data.x, data.edge_index)
                        _sync_if_cuda(device)
                        infer_times.append(time.perf_counter() - t0)

                prop_count = count_propagations(model, data)
                expected_props = rec["expected_propagations"]
                if prop_count != expected_props:
                    raise RuntimeError(
                        f"Propagation count mismatch for {rec['config']}: "
                        f"got {prop_count}, expected {expected_props}"
                    )
                rec.update(
                    status="ok",
                    error=None,
                    train_time_per_epoch=float(statistics.median(train_times)),
                    infer_time=float(statistics.median(infer_times)),
                    train_peak_mem_mib=train_peak_mib,
                    infer_peak_mem_mib=infer_peak_mib,
                    train_peak_abs_mib=train_peak_abs,
                    infer_peak_abs_mib=infer_peak_abs,
                    params_total=params_total,
                    params_with_grad=params_with_grad,
                    propagations_per_forward=prop_count,
                )
            except torch.cuda.OutOfMemoryError as exc:
                rec["status"] = "oom"
                rec["error"] = str(exc)
            except Exception as exc:
                rec["status"] = "error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                del model, optimizer
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()


def build_parser():
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Experiment harness for the KuramotoGNN study."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Emit JSON-lines task definitions.")
    p_plan.add_argument("--phase", required=True, choices=PHASES)
    p_plan.add_argument("--dataset", required=True, choices=DATASETS)
    p_plan.add_argument("--selected", default=None)

    p_run = sub.add_parser("run", help="Run a shard of tasks sequentially.")
    p_run.add_argument("--tasks", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument(
        "--shard",
        default=None,
        help="0-based shard specification 'i/n' (0 <= i < n).",
    )
    p_run.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override task max_epochs (smoke tests only).",
    )
    p_run.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Override task patience (smoke tests only).",
    )

    p_cost = sub.add_parser("cost", help="Measure runtime and memory costs.")
    p_cost.add_argument("--dataset", required=True, choices=DATASETS)
    p_cost.add_argument(
        "--selected",
        default=None,
        help="Selected hyperparameters (default: the pilot ones).",
    )
    p_cost.add_argument("--out", required=True)
    p_cost.add_argument("--warmup", type=int, default=5)
    p_cost.add_argument("--repeats", type=int, default=50)

    return parser


def main():
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "plan":
        cmd_plan(args)
    elif args.command == "run":
        cmd_run(args)
    elif args.command == "cost":
        cmd_cost(args)


if __name__ == "__main__":
    main()
