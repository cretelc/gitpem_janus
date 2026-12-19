"""Plot first-order and total Sobol indices.

    python analysis\\plot_sobol.py results\\nstar_ldt_sobol
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import set_plot_style


def plot_indices(first, total, title):
    names = total.index
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(1 + 0.8 * len(names), 4), constrained_layout=True)
    ax.bar(x - 0.2, first["S1"], 0.4, yerr=first["S1_conf"], label="First order", capsize=3)
    ax.bar(x + 0.2, total["ST"], 0.4, yerr=total["ST_conf"], label="Total", capsize=3)
    ax.set_xticks(x, names, rotation=45, ha="right")
    ax.set_ylabel("Sobol index")
    ax.set_title(title)
    ax.legend()
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Sobol output folder")
    args = parser.parse_args()
    set_plot_style()
    for total_file in sorted(args.folder.glob("*/total_sobol_indices.csv")):
        folder = total_file.parent
        total = pd.read_csv(total_file, index_col=0)
        first = pd.read_csv(folder / "first_order_sobol_indices.csv", index_col=0)
        plot_indices(first, total, folder.name).savefig(folder / "sobol_indices.png")
        print(f"Saved {folder / 'sobol_indices.png'}")
    plt.show()


if __name__ == "__main__":
    main()
