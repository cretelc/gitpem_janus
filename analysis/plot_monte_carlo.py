"""Plot Monte Carlo results.

    python analysis\\plot_monte_carlo.py results\\nstar_ldt

Histograms of the final outputs (outputs.csv), and, when the study saved
histories, the median and 5-95% band over time for each output with the
nominal run overlaid.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import set_plot_style


def plot_outputs(outputs, quantities):
    fig, axs = plt.subplots(1, len(quantities), figsize=(4 * len(quantities), 3.5),
                            constrained_layout=True, squeeze=False)
    for ax, quantity in zip(axs[0], quantities):
        values = outputs[quantity].dropna()
        ax.hist(values, bins=30, color="tab:blue", alpha=0.8)
        ax.axvline(values.median(), color="k", linestyle="--", label="median")
        ax.set_xlabel(quantity)
    axs[0, 0].set_ylabel("Samples")
    axs[0, 0].legend()
    return fig


def plot_band(ax, time, histories, nominal=None, percentiles=(5, 95)):
    low, median, high = np.nanpercentile(histories, [percentiles[0], 50, percentiles[1]], axis=0)
    ax.fill_between(time, low, high, alpha=0.3, label=f"{percentiles[0]}-{percentiles[1]}%")
    ax.plot(time, median, label="median")
    if nominal is not None:
        ax.plot(time, nominal, "k--", linewidth=1.5, label="nominal")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Monte Carlo output folder")
    args = parser.parse_args()
    set_plot_style()
    folder = args.folder

    outputs = pd.read_csv(folder / "outputs.csv")
    quantities = [c for c in outputs.columns
                  if c not in ("sample_index", "run_status", "termination_reason", "termination_time")]
    plot_outputs(outputs, quantities).savefig(folder / "mc_outputs.png")

    if (folder / "MC_time.csv").exists():
        time = np.loadtxt(folder / "MC_time.csv", delimiter=",")
        nominal = pd.read_csv(folder / "nominal_results.csv")
        fig, axs = plt.subplots(1, len(quantities), figsize=(4 * len(quantities), 3.5),
                                constrained_layout=True, squeeze=False)
        for ax, quantity in zip(axs[0], quantities):
            histories = np.atleast_2d(np.loadtxt(folder / f"MC_output_{quantity}.csv", delimiter=","))
            plot_band(ax, time, histories, nominal[quantity])
            ax.set_xlabel("Time [khr]")
            ax.set_ylabel(quantity)
        axs[0, 0].legend()
        fig.savefig(folder / "mc_histories.png")
    print(f"Saved figures to {folder}")
    plt.show()


if __name__ == "__main__":
    main()
