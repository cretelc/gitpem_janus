"""Run a study in any mode, from Python or from run_gitpem.py.

    from gitpem import run_study
    run_study("configs/studies/nstar_ldt.json", mode="nominal")
    run_study("configs/studies/nstar_ldt.json", mode="monte_carlo", samples=100)

Anything passed here overrides the study file's run block for this run only;
the study file itself is not changed. The copy saved in <output>/inputs/ is
the file as written, and <output>/run_settings.json records the settings
actually used.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Study
from .uncertainty import resolve, run_monte_carlo, run_sobol


def save_inputs(study, output):
    ''' Copy every input file next to the results so a run can be traced and repeated '''
    folder = output / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    for path in (study.path, study.thruster_file, study.facility_file, study.calibration_file,
                 study.uncertainty_file, study.failure_file):
        if path is not None:
            shutil.copy(path, folder / Path(path).name)

def save_histories(histories, output):
    ''' One MC_output_<quantity>.csv per output: rows are samples, columns are times '''
    np.savetxt(output / "MC_time.csv", histories[0]["time"], delimiter=",")
    for quantity in histories[0]:
        if quantity in ("time", "simulation_state", "termination_reason"):
            continue
        matrix = np.asarray([history[quantity] for history in histories], dtype=float)
        np.savetxt(output / f"MC_output_{quantity}.csv", matrix, delimiter=",")

DEFAULT_SUMMARY = ["Vebs", "accel_mass_loss", "screen_thickness"]

def run_single(study, simulation, output):
    simulation.run()
    results = pd.DataFrame(simulation.results.data)
    results.to_csv(output / "results.csv", index=False)
    print(f"{simulation.status}; results saved to {output / 'results.csv'}")
    final = results.iloc[-1]
    for quantity in study.run.get("outputs", DEFAULT_SUMMARY):
        print(f"  final {quantity} = {final[quantity]:.6g}")

def run_mc(study, simulation, output):
    run = study.run
    resolved = resolve(simulation, study.uncertainty["parameters"])
    with open(output / "uncertainty_resolved.json", "w", encoding="utf-8") as stream:
        json.dump(resolved, stream, indent=2)

    nominal = study.make_simulation()
    nominal.run()
    pd.DataFrame(nominal.results.data).to_csv(output / "nominal_results.csv", index=False)

    samples, outputs, histories, failures = run_monte_carlo(
        simulation, resolved, run["samples"], run["outputs"], run["seed"],
        run.get("workers", 1), run.get("save_histories", False))
    pd.DataFrame(samples).to_csv(output / "samples.csv", index=False)
    pd.DataFrame(outputs).to_csv(output / "outputs.csv", index=False)
    for failure in failures:
        pd.DataFrame(failure.pop("history")).to_csv(
            output / f"failed_sample_{failure['sample_index']:06d}_history.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(output / "failures.csv", index=False)
    if histories:
        save_histories(histories, output)
    print(f"{len(outputs)} samples completed, {len(failures)} failed; results saved to {output}")
    table = pd.DataFrame(outputs)[run["outputs"]].describe(percentiles=[0.05, 0.5, 0.95])
    print(table.loc[["mean", "std", "5%", "50%", "95%"]].T.to_string(float_format="{:.6g}".format))

def save_indices(result, folder, second_order):
    folder.mkdir(exist_ok=True)
    if result is None:
        (folder / "sobol_not_calculated.txt").write_text(
            "Sobol indices are undefined because this output was constant or not finite.\n")
        return
    frames = result.to_df()
    frames[0].to_csv(folder / "total_sobol_indices.csv")
    frames[1].to_csv(folder / "first_order_sobol_indices.csv")
    if second_order:
        frames[2].to_csv(folder / "second_order_sobol_indices.csv")

def save_checkpoints(times, values, indices, names, output):
    ''' checkpoints/<quantity>_values.csv: rows are samples, columns are times.
        checkpoints/<quantity>_sobol_indices.csv: first-order and total indices
        for every parameter at every checkpoint (NaN where undefined). '''
    folder = output / "checkpoints"
    folder.mkdir(exist_ok=True)
    np.savetxt(folder / "checkpoint_times_khr.csv", times, delimiter=",")
    for quantity, matrix in values.items():
        pd.DataFrame(matrix, columns=times).to_csv(folder / f"{quantity}_values.csv", index=False)
        rows = []
        for time, result in zip(times, indices[quantity]):
            for i, name in enumerate(names):
                rows.append({"time_khr": time, "parameter": name,
                             "S1": result["S1"][i] if result else np.nan,
                             "S1_conf": result["S1_conf"][i] if result else np.nan,
                             "ST": result["ST"][i] if result else np.nan,
                             "ST_conf": result["ST_conf"][i] if result else np.nan})
        pd.DataFrame(rows).to_csv(folder / f"{quantity}_sobol_indices.csv", index=False)

def run_sb(study, simulation, output):
    run = study.run
    resolved = resolve(simulation, study.uncertainty["parameters"])
    second_order = run.get("second_order", True)
    checkpoints = run.get("checkpoints") or {}
    (problem, rows, outputs, indices, times, checkpoint_values,
     checkpoint_indices) = run_sobol(simulation, resolved, run["base_samples"], run["outputs"],
                                     second_order, run["seed"], run.get("workers", 1),
                                     study.failure_settings(), checkpoints.get("interval_khr"),
                                     checkpoints.get("outputs", []))
    with open(output / "sobol_problem.json", "w", encoding="utf-8") as stream:
        json.dump(problem, stream, indent=2)
    pd.DataFrame(rows, columns=problem["names"]).to_csv(output / "samples.csv", index=False)
    pd.DataFrame(outputs).to_csv(output / "outputs.csv", index=False)
    for quantity, result in indices.items():
        save_indices(result, output / quantity, second_order)
    if times is not None:
        save_checkpoints(times, checkpoint_values, checkpoint_indices, problem["names"], output)
    print(f"Sobol results saved to {output}")



MODES = {"single": run_single, "monte_carlo": run_mc, "sobol": run_sb}
ALIASES = {"nominal": "single", "mc": "monte_carlo"}


def run_study(study_file, mode=None, samples=None, output_dir=None, seed=None, workers=None,
              save_histories=None):
    ''' Run a study file and return the output folder.

        mode: "nominal" (or "single"), "monte_carlo" (or "mc"), or "sobol".
        None keeps the value in the study file. samples sets the Monte Carlo
        sample count, or the Sobol base sample count. '''
    study = Study(study_file)
    run = study.run
    if mode is not None:
        run["mode"] = mode
    run["mode"] = ALIASES.get(run["mode"], run["mode"])
    if run["mode"] not in MODES:
        raise ValueError(f"run.mode must be one of nominal, monte_carlo or sobol, not {run['mode']!r}")
    if samples is not None:
        run["base_samples" if run["mode"] == "sobol" else "samples"] = int(samples)
    for key, value in (("output_dir", output_dir), ("seed", seed), ("workers", workers),
                       ("save_histories", save_histories)):
        if value is not None:
            run[key] = str(value) if key == "output_dir" else value
    if run["mode"] != "single" and not study.uncertainty:
        raise ValueError(f"run.mode {run['mode']!r} needs an \"uncertainty\" file in the study")
    needed = {"monte_carlo": ["samples", "seed", "outputs"],
              "sobol": ["base_samples", "seed", "outputs"]}.get(run["mode"], [])
    missing = [key for key in needed + ["dt_khr", "output_dir"] if key not in run]
    if missing:
        raise KeyError(f"The study's run block is missing {missing} for mode {run['mode']!r}")

    output = Path(run["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    save_inputs(study, output)
    with open(output / "run_settings.json", "w", encoding="utf-8") as stream:
        json.dump(run, stream, indent=2)
    print(f"Running {study.path.name} in {'nominal' if run['mode'] == 'single' else run['mode']} mode")
    MODES[run["mode"]](study, study.make_simulation(), output)
    return output
