"""Phase vs. frequency synchronization of trained KuramotoGNNs on Cora.

Trains KuramotoGNN with learned natural frequencies and with all natural
frequencies set to zero (T = 16, protocol of blog Figure 3), then integrates
the trained layer from X(0) on a time grid and records, per time t:
* `spread`: the standard deviation over nodes of the phases x_i(t), averaged
  over channels, relative to t = 0. It tends to 0 under phase
  synchronization (all nodes of a channel share one phase).
* `velocity_spread`: the standard deviation over nodes of the phase velocity
  dx_i/dt (finite differences on the grid), averaged over channels, relative
  to the first grid interval. It tends to 0 under frequency synchronization
  (all nodes rotate at one common rate, at fixed phase offsets).
* `dirichlet`: the normalized Dirichlet energy of the phases (see
  `common.smoothness`), which is scale-free.
* `order`: the order parameter |mean_i exp(i x_i(t))|, averaged over
  channels. It is close to 1 whenever the phases of a channel span much less
  than 2 pi, as they do here, so it is recorded but not plotted.
The model keeps the weights of the epoch selected by validation accuracy, at
which `test` is measured. The grid uses RK4 with step size `--grid_step`
(default: 1, the step size of training); `test_grid` is the test accuracy of
the final grid state, which equals `test` at step size 1 and checks whether a
finer grid follows the trained dynamics.

Writes `metrics.json`, `trajectories.pt` (one channel per model),
`synchronization.png` and `phases.gif` (that channel's phases minus their
mean, one row per class). `--plot_only` redraws the figures from these files.

Example:
    python synchronization.py --out_dir results/synchronization
"""
import argparse
import json
import os
import os.path as osp

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--time', type=float, default=16.0)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--grid_step', type=float, default=1.0)
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--out_dir', type=str, required=True)
parser.add_argument('--plot_only', action='store_true')
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
METRICS = osp.join(args.out_dir, 'metrics.json')
TRAJECTORIES = osp.join(args.out_dir, 'trajectories.pt')


def run():
    from common import (
        get_device,
        load_cora,
        make_kuramoto,
        seed_everything,
        smoothness,
        train_eval,
    )

    device = get_device()
    dataset, data, adj_t = load_cora(device)
    num_steps = round(args.time / args.grid_step)
    grid = [i * args.grid_step for i in range(num_steps + 1)]

    metrics, trajectories = {}, {}
    for name, zero_omega in [('learned', False), ('zero', True)]:
        seed_everything(args.seed)
        model = make_kuramoto(dataset, time=args.time,
                              zero_omega=zero_omega).to(device)
        res = train_eval(model, data, adj_t, epochs=args.epochs,
                         restore_best=True)
        print(f'{name} frequencies: test {100 * res["test"]:.1f}% '
              f'(epoch {res["epoch"]})', flush=True)
        model.eval()
        conv = model.conv
        conv.step_size = args.grid_step
        states = []
        with torch.no_grad():
            x0, omega = model.phases(data.x, adj_t)
            states.append(x0)
            for t in grid[1:]:
                # Integrate from X(0) for each t, since attention and default
                # natural frequencies are computed from the layer input:
                conv.time = t
                states.append(conv(x0, adj_t, omega=omega))
            h = states[-1] if model.act is None else model.act(states[-1])
            pred = model.decoder(h).argmax(dim=-1)
            mask = data.test_mask
            test_grid = (pred[mask] == data.y[mask]).float().mean().item()
        xs = torch.stack(states).double().cpu()  # [times, nodes, channels]
        vel = (xs[1:] - xs[:-1]) / args.grid_step
        std = xs.std(dim=1)  # [times, channels]
        vel_std = vel.std(dim=1)
        edge_index = data.edge_index.cpu()
        metrics[name] = dict(
            test=res['test'], best_epoch=res['epoch'],
            test_grid=test_grid, time=grid,
            spread=(std.mean(-1) / std[0].mean()).tolist(),
            velocity_time=[t + args.grid_step / 2 for t in grid[:-1]],
            velocity_spread=(vel_std.mean(-1) / vel_std[0].mean()).tolist(),
            dirichlet=[smoothness(s, edge_index)['dirichlet'] for s in xs],
            order=torch.polar(torch.ones_like(xs),
                              xs).mean(dim=1).abs().mean(-1).tolist(),
        )
        channel = int(std[0].argmax())  # The most spread channel at t = 0.
        trajectories[name] = dict(channel=channel,
                                  phases=xs[:, :, channel].float())
        print(f'  test accuracy at grid step {args.grid_step}: '
              f'{100 * test_grid:.1f}%, relative spread at T: '
              f'{metrics[name]["spread"][-1]:.3f}, relative velocity spread '
              f'at T: {metrics[name]["velocity_spread"][-1]:.3f}', flush=True)

    with open(METRICS, 'w') as f:
        json.dump(metrics, f)
    torch.save(dict(trajectories=trajectories, y=data.y.cpu(), time=grid),
               TRAJECTORIES)


def plot():
    from matplotlib.animation import FuncAnimation, PillowWriter
    from plot_style import SERIES, TEXT_SECONDARY, label_ends, setup
    plt = setup()

    with open(METRICS) as f:
        metrics = json.load(f)
    saved = torch.load(TRAJECTORIES)
    trajectories, y, grid = saved['trajectories'], saved['y'], saved['time']

    series = {'learned': SERIES['kuramoto'], 'zero': SERIES['kuramoto_omega0']}
    labels = {'learned': 'learned frequencies', 'zero': 'zero frequencies'}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for name, m in metrics.items():
        color, marker, _ = series[name]
        kw = dict(color=color, label=labels[name])
        axes[0].plot(m['time'], m['spread'], **kw)
        axes[1].plot(m['velocity_time'], m['velocity_spread'], **kw)
        axes[2].plot(m['time'], m['dirichlet'], **kw)
    titles = [
        'Spread of phases (relative to t = 0)\n0 = phase synchronization',
        'Spread of phase velocities (relative)\n0 = frequency '
        'synchronization',
        'Dirichlet energy of phases',
    ]
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_xlabel('time t')
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, grid[-1])
    top = max(max(m['dirichlet']) for m in metrics.values())
    label_ends(axes[2], [(m['time'][-1], m['dirichlet'][-1], labels[name])
                         for name, m in metrics.items()], 0.07 * top)
    fig.legend(*axes[2].get_legend_handles_labels(), loc='upper center',
               ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 0.88, 0.92))
    fig.savefig(osp.join(args.out_dir, 'synchronization.png'), dpi=150)
    plt.close(fig)

    # One row per class, with vertical jitter; phases are centered on their
    # mean, and each panel keeps one horizontal scale for all t. Rows carry
    # the class, so color only identifies the model.
    generator = torch.Generator().manual_seed(0)
    rows = y + 0.6 * (torch.rand(y.size(0), generator=generator) - 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    scatters, centered = {}, {}
    for ax, name in zip(axes, trajectories):
        phases = trajectories[name]['phases']
        centered[name] = phases - phases.mean(dim=1, keepdim=True)
        limit = 1.05 * float(centered[name].abs().quantile(0.995))
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-0.6, int(y.max()) + 0.6)
        ax.set_yticks(range(int(y.max()) + 1))
        ax.grid(False)
        ax.set_xlabel('phase minus mean phase (one channel)')
        ax.set_title(labels[name])
        scatters[name] = ax.scatter(centered[name][0], rows,
                                    color=series[name][0], s=5, alpha=0.5,
                                    linewidths=0)
    axes[0].set_ylabel('class')
    stamp = fig.text(0.5, 0.01, '', ha='center', color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    def update(i):
        for name, scatter in scatters.items():
            scatter.set_offsets(
                torch.stack([centered[name][i], rows], dim=-1))
        stamp.set_text(f't = {grid[i]:.2f}')
        return list(scatters.values()) + [stamp]

    anim = FuncAnimation(fig, update, frames=len(grid), blit=False)
    anim.save(osp.join(args.out_dir, 'phases.gif'),  # About 6 s per loop.
              writer=PillowWriter(fps=max(2, round(len(grid) / 6))))
    print('wrote', sorted(os.listdir(args.out_dir)))


if not args.plot_only:
    run()
plot()
