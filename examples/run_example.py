"""GIT PEM NSTAR ELT example: a nominal run and a Monte Carlo run, with plots.

    python examples/run_example.py                 # 100 Monte Carlo samples
    python examples/run_example.py --samples 500   # more samples
    python examples/run_example.py --show          # also open the figures

It needs no setup beyond `pip install -r requirements.txt` and works from any
folder. It uses configs/studies/nstar_elt.json (the NSTAR Extended Life Test) and writes everything to examples/results/:

    nominal/      results.csv (one row per time step) and nominal_history.png
    monte_carlo/  samples.csv, outputs.csv, MC_output_*.csv histories,
                  mc_outputs.png (histograms) and mc_histories.png (5-95% bands)

To model something else, copy configs/studies/nstar_elt.json, point it at your own
thruster, facility, calibration and uncertainty files, and pass it with
--study (its results go to results/<study name>/). README.md explains
every file.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_STUDY = ROOT / "configs" / "studies" / "nstar_elt.json"
sys.path.insert(0, str(ROOT))                 # the gitpem package
sys.path.insert(0, str(ROOT / "analysis"))    # the plotting helpers

import matplotlib
import numpy as np
import pandas as pd

from gitpem import run_study


def main():
    parser = argparse.ArgumentParser(description="Run the GIT PEM starter example.")
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY,
                        help="study file to run (default: the NSTAR ELT study)")
    parser.add_argument("--samples", type=int, default=100, help="Monte Carlo samples (default 100)")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes for Monte Carlo")
    parser.add_argument("--show", action="store_true", help="open the figures in a window")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_monte_carlo import plot_band, plot_outputs
    from plot_results import plot_history
    from plot_style import set_plot_style
    set_plot_style()

    # The bundled example writes to examples/results/; another study writes
    # to results/<study name>/ under the folder you run from.
    default = args.study.resolve() == DEFAULT_STUDY.resolve()
    results = HERE / "results" if default else Path("results") / args.study.stem

    # 1. Nominal run: every input at its nominal value, one time history.
    print("\n=== 1. Nominal run ===")
    nominal_folder = run_study(args.study, mode="nominal", output_dir=results / "nominal")
    nominal = pd.read_csv(nominal_folder / "results.csv")
    plot_history(nominal, "Nominal run").savefig(nominal_folder / "nominal_history.png")
    print(f"Figure: {nominal_folder / 'nominal_history.png'}")

    # 2. Monte Carlo: draw the uncertain inputs from the uncertainty file and
    #    run the mission once per sample.
    print(f"\n=== 2. Monte Carlo run, {args.samples} samples ===")
    mc_folder = run_study(args.study, mode="monte_carlo", samples=args.samples,
                          workers=args.workers, save_histories=True,
                          output_dir=results / "monte_carlo")
    outputs = pd.read_csv(mc_folder / "outputs.csv")
    quantities = [c for c in outputs.columns
                  if c not in ("sample_index", "run_status", "termination_reason", "termination_time")]
    plot_outputs(outputs, quantities).savefig(mc_folder / "mc_outputs.png")

    time = np.loadtxt(mc_folder / "MC_time.csv", delimiter=",")
    mc_nominal = pd.read_csv(mc_folder / "nominal_results.csv")
    fig, axs = plt.subplots(1, len(quantities), figsize=(4 * len(quantities), 3.5),
                            constrained_layout=True, squeeze=False)
    for ax, quantity in zip(axs[0], quantities):
        histories = np.atleast_2d(np.loadtxt(mc_folder / f"MC_output_{quantity}.csv", delimiter=","))
        plot_band(ax, time, histories, mc_nominal[quantity])
        ax.set_xlabel("Time [khr]")
        ax.set_ylabel(quantity)
    axs[0, 0].legend()
    fig.savefig(mc_folder / "mc_histories.png")
    print(f"Figures: {mc_folder / 'mc_outputs.png'} and {mc_folder / 'mc_histories.png'}")

    print(f"\nDone. Everything is in {results}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
