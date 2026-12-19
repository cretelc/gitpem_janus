"""GIT PEM command line.

    python run_gitpem.py configs/studies/nstar_ldt.json
    python run_gitpem.py configs/studies/nstar_ldt.json --mode nominal
    python run_gitpem.py configs/studies/nstar_ldt.json --mode monte_carlo --samples 200

The study file sets the run mode (nominal, monte_carlo or sobol), the mission,
the calibration, and the thruster, facility and uncertainty files to use. The
options below override the study's run block for one run without editing it.
"""
import argparse
import sys
from pathlib import Path

from gitpem.runner import run_study


def main():
    parser = argparse.ArgumentParser(description="Run a GIT PEM study.")
    parser.add_argument("study", type=Path, help="study JSON file")
    parser.add_argument("--mode", choices=["nominal", "single", "monte_carlo", "mc", "sobol"],
                        help="override run.mode (nominal and single are the same)")
    parser.add_argument("--samples", type=int,
                        help="override run.samples (Monte Carlo) or run.base_samples (Sobol)")
    parser.add_argument("--output", help="override run.output_dir")
    parser.add_argument("--seed", type=int, help="override run.seed")
    parser.add_argument("--workers", type=int, help="override run.workers (parallel processes)")
    parser.add_argument("--save-histories", action="store_true", default=None,
                        help="save every Monte Carlo sample's time history")
    args = parser.parse_args()
    try:
        run_study(args.study, mode=args.mode, samples=args.samples, output_dir=args.output,
                  seed=args.seed, workers=args.workers, save_histories=args.save_histories)
    except (KeyError, ValueError, FileNotFoundError) as error:
        sys.exit(f"Error: {error.args[0] if error.args else error}")


if __name__ == "__main__":
    main()
