"""Plot Eckstein sputter yields from the GIT PEM fit registry.

    python analysis\\plot_sputter_yields.py --species Xe Kr --targets Molybdenum Graphite
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gitpem.propellant import species_by_name
from gitpem.sputtering import sputter_parameters
from gitpem.thruster import material_by_name

from plot_style import set_plot_style


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", nargs="+", default=["Xe"])
    parser.add_argument("--targets", nargs="+", default=["Molybdenum", "Graphite"])
    parser.add_argument("--energy", nargs=2, type=float, default=[10, 1000], help="eV range")
    args = parser.parse_args()
    set_plot_style()

    E = np.logspace(np.log10(args.energy[0]), np.log10(args.energy[1]), 500)
    fig, ax = plt.subplots(constrained_layout=True)
    for name in args.species:
        species = species_by_name(name)
        for target in args.targets:
            fit = sputter_parameters(species, material_by_name(target))
            Y = species.atoms_per_particle * fit.calculate_yield(E / species.atoms_per_particle)
            ax.loglog(E, Y, label=f"{species.name} on {target}")
    ax.set_xlabel("Ion energy [eV]")
    ax.set_ylabel("Sputter yield [atoms/ion]")
    ax.set_ylim(1e-7, 3)
    ax.grid(which="both")
    ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
