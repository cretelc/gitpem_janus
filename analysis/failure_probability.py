"""Failure probability over time from Monte Carlo histories.

    python analysis\\failure_probability.py results\\next_ldt --criteria configs\\failure\\NEXT.json --profile LDT_2013_Table1

The Monte Carlo study must set "save_histories": true. Uses the same failure
criteria files as the Sobol lifetime studies. A sample fails a criterion at the
first saved time it crosses the threshold (no interpolation). With the
first_passage definition a failed sample stays failed; with snapshot it is
counted only while it is past the threshold.

Writes failure_probabilities.csv, failure_times.csv and failure_probability.png
next to the run outputs. Probabilities are over the successful samples.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import set_plot_style

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gitpem.failure import load_criteria

# Histories that already hold the fraction of each grid's initial mass lost
MASS_FRACTIONS = {"accel_mass_loss": "accel_mass_loss_fraction",
                  "screen_mass_loss": "screen_mass_loss_fraction"}


def load_history(folder, quantity):
    path = folder / f"MC_output_{quantity}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}; rerun the Monte Carlo study with save_histories true")
    return np.loadtxt(path, delimiter=",", ndmin=2)

def half_spacing(folder, samples):
    ''' Aperture half-spacing of every sample, mm '''
    if "aperture_spacing" in samples:
        return samples["aperture_spacing"].to_numpy()[:, None] / 2
    for path in (folder / "inputs").glob("*.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        if "throttles" in document:
            return document["aperture_spacing"] / 2
    raise FileNotFoundError("No thruster file in the run's inputs folder")

def metric(folder, criterion, samples):
    ''' Criterion value at every saved time, samples by times '''
    name = criterion["metric"]
    if name == "fraction_of_initial_mass_lost":
        return load_history(folder, MASS_FRACTIONS[criterion["source_quantity"]])
    values = load_history(folder, criterion["source_quantity"])
    if name == "absolute_value":
        return np.abs(values)
    if name == "fraction_of_initial_value_remaining":
        return values / values[:, :1]
    if name == "minimum_fraction_of_aperture_half_spacing":
        secondary = load_history(folder, criterion["secondary_source_quantity"])
        reference = criterion.get("reference_value", half_spacing(folder, samples))
        return np.minimum(values, secondary) / reference
    return values

def crossed(values, criterion):
    past = values >= criterion["threshold"] if criterion["operator"] == ">=" else values <= criterion["threshold"]
    return past & np.isfinite(values)

def first_time(crossings, time):
    result = np.full(crossings.shape[0], np.nan)
    hit = crossings.any(axis=1)
    result[hit] = time[crossings.argmax(axis=1)[hit]]
    return result


def failure_probability(folder, criteria_file, profile):
    time = np.loadtxt(folder / "MC_time.csv", delimiter=",", ndmin=1)
    outputs = pd.read_csv(folder / "outputs.csv")
    samples = pd.read_csv(folder / "samples.csv").set_index("sample_index").loc[outputs["sample_index"]]
    criteria, settings = load_criteria(criteria_file, profile)
    first_passage = settings.get("probability_definition", "first_passage") == "first_passage"

    probabilities = {}
    times = {"sample_index": outputs["sample_index"].to_numpy()}
    net = np.zeros((len(outputs), len(time)), dtype=bool)
    for criterion in criteria:
        crossings = crossed(metric(folder, criterion, samples), criterion)
        if crossings.shape != net.shape:
            raise ValueError(f"{criterion['source_quantity']} history does not match outputs.csv")
        net |= crossings
        times[f"{criterion['name']}_time_khr"] = first_time(crossings, time)
        if first_passage:
            crossings = np.maximum.accumulate(crossings, axis=1)
        probabilities[f"{criterion['name']}_probability"] = crossings.mean(axis=0)
    times["net_failure_time_khr"] = first_time(net, time)
    if first_passage:
        net = np.maximum.accumulate(net, axis=1)
    probabilities["net_failure_probability"] = net.mean(axis=0)

    pd.DataFrame({"time_khr": time, **probabilities}).to_csv(folder / "failure_probabilities.csv", index=False)
    pd.DataFrame(times).to_csv(folder / "failure_times.csv", index=False)
    return time, probabilities, criteria


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Monte Carlo output folder")
    parser.add_argument("--criteria", type=Path, required=True, help="configs/failure file")
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()
    set_plot_style()
    time, probabilities, criteria = failure_probability(args.folder, args.criteria, args.profile)

    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    ax.plot(time, 100 * probabilities["net_failure_probability"], color="0.35", linewidth=3,
            label="Net failure probability")
    for criterion in criteria:
        ax.plot(time, 100 * probabilities[f"{criterion['name']}_probability"], linewidth=1.6,
                label=criterion["name"].replace("_", " "))
    ax.set(xlabel="Time [khr]", ylabel="Failure probability [%]", ylim=(0, 100))
    ax.legend(fontsize=8)
    fig.savefig(args.folder / "failure_probability.png", dpi=300)
    print(f"Saved failure probability results in {args.folder}")


if __name__ == "__main__":
    main()
