"""Shared matplotlib style for every GIT PEM figure."""
import matplotlib as mpl


def set_plot_style():
    mpl.rcParams.update({
        'font.family': 'serif', 'font.size': 12, 'mathtext.fontset': 'cm',
        'axes.titlesize': 14, 'axes.labelsize': 12,
        'lines.linewidth': 2, 'lines.markersize': 6,
        'xtick.labelsize': 10, 'ytick.labelsize': 10,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'axes.grid': True, 'grid.alpha': 0.3,
        'legend.fontsize': 10, 'legend.frameon': False,
        'figure.dpi': 100, 'figure.figsize': (6, 4),
    })
