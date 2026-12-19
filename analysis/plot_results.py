"""Plot the time histories of one run.

    python analysis\\plot_results.py results\\nstar_ldt

Reads results.csv (single mode) or nominal_results.csv (Monte Carlo mode) and
saves the figures next to it.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import set_plot_style

PANELS = [
    ("Vebs", r"$V_{ebs}$ [V]"),
    (("downstream_accel_radius", "upstream_accel_radius"), "Accel radius [mm]"),
    (("accel_thickness", "screen_thickness"), "Thickness [mm]"),
    (("accel_mass_loss", "screen_mass_loss"), "Mass loss [mg]"),
    (("accel_aperture_current", "accel_face_current"), "CEX current [A]"),
    ("kinetic_target_atom_backflux", r"Backflux [m$^{-2}$ s$^{-1}$]"),
]


def plot_history(data, title=""):
    fig, axs = plt.subplots(3, 2, figsize=(10, 9), sharex=True, constrained_layout=True)
    for ax, (columns, label) in zip(axs.flat, PANELS):
        for column in ([columns] if isinstance(columns, str) else columns):
            ax.plot(data["time"], data[column], label=column)
        ax.set_ylabel(label)
        if not isinstance(columns, str):
            ax.legend()
    for ax in axs[-1]:
        ax.set_xlabel("Time [khr]")
    fig.suptitle(title)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="run output folder")
    args = parser.parse_args()
    set_plot_style()
    for name in ("results.csv", "nominal_results.csv"):
        path = args.folder / name
        if path.exists():
            fig = plot_history(pd.read_csv(path), f"{args.folder.name}: {path.stem}")
            fig.savefig(args.folder / f"{path.stem}.png")
            print(f"Saved {args.folder / (path.stem + '.png')}")
    plt.show()


if __name__ == "__main__":
    main()
