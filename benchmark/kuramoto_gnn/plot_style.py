"""Shared style of the figures of the KuramotoGNN experiments.

Each model keeps one color and marker in every figure (a fixed categorical
order, validated for color-vision deficiencies); text stays in neutral inks,
and grids and axes are recessive hairlines.
"""
SERIES = {  # name: (color, marker, label)
    'kuramoto': ('#257de0', 'o', 'KuramotoGNN, learned frequencies'),
    'kuramoto_omega0': ('#f47230', 's', 'KuramotoGNN, zero frequencies'),
    'diffusion': ('#00b894', 'D', 'Diffusion (GRAND-l)'),
    'gcn': ('#f2a600', '^', 'GCN'),
    'antisymmetric': ('#7e52b5', 'v', 'Anti-Symmetric DGN'),
    'gcnii': ('#cf427c', 'P', 'GCNII'),
}
TEXT, TEXT_SECONDARY, GRID, AXIS = '#191919', '#666666', '#e6e6e6', '#bdbdbd'


def setup():
    r"""Returns :obj:`matplotlib.pyplot` with the shared style applied."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'font.family': 'sans-serif',
        'font.size': 9,
        'text.color': TEXT,
        'axes.titlecolor': TEXT,
        'axes.titlesize': 10,
        'axes.titlelocation': 'left',
        'axes.labelcolor': TEXT_SECONDARY,
        'axes.edgecolor': AXIS,
        'axes.linewidth': 0.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.grid.axis': 'y',
        'axes.axisbelow': True,
        'grid.color': GRID,
        'grid.linewidth': 0.6,
        'grid.linestyle': '-',
        'xtick.color': TEXT_SECONDARY,
        'ytick.color': TEXT_SECONDARY,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'lines.linewidth': 1.4,
        'lines.markersize': 5,
        'lines.markeredgecolor': 'white',  # A surface ring on overlaps.
        'lines.markeredgewidth': 0.8,
        'legend.frameon': False,
    })
    return plt


def label_ends(ax, ends, min_gap):
    r"""Direct-labels series at their last points, in the text color,
    spreading labels that would overlap by at least :obj:`min_gap`."""
    ends = sorted(ends, key=lambda e: e[1])  # (x, y, text)
    placed = []
    for x, y, text in ends:
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=8, color=TEXT,
                    annotation_clip=False)
