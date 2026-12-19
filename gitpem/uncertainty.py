"""Monte Carlo and Sobol analyses around the nominal simulation.

Each uncertain parameter is given as a distribution and a width:
  "width_percent": percent of the nominal value (half-width for uniform,
                   standard deviation for normal and lognormal)
  "width":         the same, in the parameter's own units
The center is always the nominal value from the configuration. A throttle-level
parameter gets one independent draw per throttle level, centered on that
throttle's nominal value, and every segment at that throttle uses it. Prefix
it with a throttle name (TH15:) to vary it only at that throttle.
"""
import copy
import math
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import expand, get_nominal, set_parameter
from .failure import FirstFailureMonitor, failure_time_outputs, initial_references

DISTRIBUTIONS = ("uniform", "normal", "lognormal")


## Resolving the uncertainty definition ##
def resolve(simulation, parameters):
    ''' Returns {sampled name: {"distribution", "params", "nominal"}} '''
    resolved = {}
    for name, definition in parameters.items():
        distribution = definition["distribution"].lower()
        if distribution not in DISTRIBUTIONS:
            raise ValueError(f"{name}: distribution must be one of {DISTRIBUTIONS}")
        if ("width_percent" in definition) == ("width" in definition):
            raise ValueError(f"{name}: give exactly one of width_percent or width")
        for sampled_name in expand(simulation, name):
            nominal = float(get_nominal(simulation, sampled_name))
            if "width_percent" in definition:
                width = abs(nominal) * float(definition["width_percent"]) / 100.0
            else:
                width = float(definition["width"])
            params = [nominal - width, nominal + width] if distribution == "uniform" else [nominal, width]
            resolved[sampled_name] = {"distribution": distribution, "params": params,
                                      "nominal": nominal}
    return resolved

def apply_sample(simulation, sample):
    for name, value in sample.items():
        set_parameter(simulation, name, value)

def sample_distribution(specification, generator):
    distribution = specification["distribution"]
    a, b = specification["params"]
    if distribution == "uniform":
        return generator.uniform(a, b)
    if distribution == "normal":
        return generator.normalvariate(a, b)
    # lognormal with linear-space mean a and standard deviation b
    sigma_squared = math.log(1 + b**2 / a**2)
    mu = math.log(a) - sigma_squared / 2
    return generator.lognormvariate(mu, math.sqrt(sigma_squared))


## Running one realization ##
def evaluate(template, quantities, return_history, sample):
    simulation = copy.deepcopy(template)
    apply_sample(simulation, sample)
    try:
        results = simulation.run()
    except Exception as error:
        return {"success": False, "error": f"{type(error).__name__}: {error}",
                "failure_time": simulation.time, "history": simulation.results.data}
    output = {quantity: results.data[quantity][-1] for quantity in quantities}
    output.update(run_status=simulation.status,
                  termination_reason=simulation.termination_reason or "",
                  termination_time=simulation.termination_time)
    return {"success": True, "output": output,
            "history": results.data if return_history else None}

_WORKER = {}

def _init_worker(function, arguments):
    _WORKER.update(function=function, arguments=arguments)

def _work(sample):
    return _WORKER["function"](*_WORKER["arguments"], sample)

def evaluate_all(function, arguments, samples, workers):
    ''' function(*arguments, sample) for every sample, in order, in parallel
        processes when workers > 1 '''
    if workers == 1:
        for sample in samples:
            yield function(*arguments, sample)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker, initargs=(function, arguments)) as pool:
        yield from pool.map(_work, samples)

def progress(completed, total, width=20):
    filled = width * completed // total
    print(f"\r[{'=' * filled}{'-' * (width - filled)}] {completed}/{total}",
          end="\n" if completed == total else "", flush=True)


## Monte Carlo ##
def draw_samples(resolved, number_of_samples, seed):
    ''' All inputs are drawn up front so parallel runs are reproducible '''
    generator = random.Random(seed)
    return [{name: sample_distribution(spec, generator) for name, spec in resolved.items()}
            for _ in range(number_of_samples)]

def run_monte_carlo(template, resolved, number_of_samples, quantities, seed=42,
                    workers=1, return_histories=False):
    samples = draw_samples(resolved, number_of_samples, seed)
    outputs, histories, failures = [], [], []
    evaluated = evaluate_all(evaluate, (template, quantities, return_histories), samples, workers)
    for index, (sample, result) in enumerate(zip(samples, evaluated)):
        if result["success"]:
            outputs.append({"sample_index": index, **result["output"]})
            if return_histories:
                histories.append(result["history"])
        else:
            failures.append({"sample_index": index, "error": result["error"],
                             "failure_time": result["failure_time"], "history": result["history"]})
        progress(index + 1, number_of_samples)
    samples = [{"sample_index": index, **sample} for index, sample in enumerate(samples)]
    return samples, outputs, histories, failures


## Sobol ##
def sobol_problem(resolved):
    dists = {"uniform": "unif", "normal": "norm"}
    for name, spec in resolved.items():
        if spec["distribution"] not in dists:
            raise ValueError(f"{name}: Sobol analysis supports uniform and normal distributions")
    return {"num_vars": len(resolved),
            "names": list(resolved),
            "dists": [dists[spec["distribution"]] for spec in resolved.values()],
            "bounds": [list(spec["params"]) for spec in resolved.values()]}

def checkpoint_grid(simulation, interval_khr):
    ''' Checkpoints from zero through the mission end. Segment durations and the
        interval must be whole time steps so checkpoints land on stored states. '''
    if not math.isfinite(interval_khr) or interval_khr <= 0:
        raise ValueError("checkpoints.interval_khr must be finite and positive")
    durations = [duration for _, duration in simulation.mission]
    for value in [interval_khr, *durations]:
        if not math.isclose(value / simulation.dt, round(value / simulation.dt), rel_tol=0, abs_tol=1e-7):
            raise ValueError("The checkpoint interval and every segment duration must be "
                             "whole multiples of dt_khr")
    end = sum(durations)
    times = np.arange(int(math.floor(end / interval_khr + 1e-10)) + 1) * interval_khr
    if math.isclose(times[-1], end, rel_tol=0, abs_tol=1e-8):
        times[-1] = end
    else:
        times = np.append(times, end)
    return times

def nearest_states(times, checkpoint_times):
    ''' Index of the stored state nearest each checkpoint (never interpolated) '''
    positions = np.clip(np.searchsorted(times, checkpoint_times), 0, len(times) - 1)
    previous = np.maximum(positions - 1, 0)
    return np.where(np.abs(times[previous] - checkpoint_times)
                    < np.abs(times[positions] - checkpoint_times), previous, positions)

def failure_outputs(simulation, failure, references):
    if failure["mode"] != "until_first_failure":
        horizon = sum(duration for _, duration in simulation.mission)
        return failure_time_outputs(simulation.results, failure, references, horizon,
                                    simulation.termination_time)
    if simulation.first_failure_time_khr is None:
        return {"time_to_failure_hr": np.nan,
                "capped_time_to_failure_hr": 1000.0 * failure["safety_cap_khr"],
                "failure_by_cap": 0, "failure_mode": "safety_cap"}
    return {"time_to_failure_hr": 1000.0 * simulation.first_failure_time_khr,
            "capped_time_to_failure_hr": 1000.0 * simulation.first_failure_time_khr,
            "failure_by_cap": 1, "failure_mode": simulation.first_failure_mode}

def evaluate_sobol(template, quantities, failure, checkpoint_times, checkpoint_quantities, sample):
    ''' Final values of quantities, failure outputs, and checkpoint values of
        checkpoint_quantities (plus model_active) at checkpoint_times '''
    simulation = copy.deepcopy(template)
    apply_sample(simulation, sample)
    if failure is not None:
        references = initial_references(simulation)
        if failure["mode"] == "until_first_failure":
            simulation.failure_monitor = FirstFailureMonitor(failure, references)
    try:
        results = simulation.run()
    except Exception as error:
        return {"success": False, "error": f"{type(error).__name__}: {error}"}
    output = {quantity: results.data[quantity][-1] for quantity in quantities}
    if failure is not None:
        output.update(failure_outputs(simulation, failure, references))
    checkpoints = {}
    if checkpoint_times is not None:
        times = np.asarray(results.data["time"], dtype=float)
        positions = nearest_states(times, checkpoint_times)
        # A first-failure run stops at the failure; later checkpoints keep its final state
        if failure is None and not np.allclose(times[positions], checkpoint_times, rtol=0, atol=1e-8):
            raise ValueError("Checkpoint times must match stored simulation times")
        for quantity in dict.fromkeys([*checkpoint_quantities, "model_active"]):
            checkpoints[quantity] = np.asarray(results.data[quantity], dtype=float)[positions]
    return {"success": True, "output": output, "checkpoints": checkpoints}

def run_sobol(template, resolved, base_samples, quantities, second_order=True, seed=42, workers=1,
              failure=None, checkpoint_interval_khr=None, checkpoint_quantities=()):
    ''' Saltelli samples and Sobol indices for the final value of each quantity.
        With failure settings, also for the failure times; with checkpoints,
        also for each checkpoint quantity at every checkpoint time. '''
    from SALib.analyze import sobol as sobol_analyzer
    from SALib.sample import sobol as sobol_sampler

    checkpoint_times = None
    if checkpoint_interval_khr is not None:
        if failure is not None and failure["mode"] != "until_first_failure":
            raise ValueError("Checkpoints with failure settings need until_first_failure mode")
        checkpoint_times = checkpoint_grid(template, checkpoint_interval_khr)
    problem = sobol_problem(resolved)
    rows = sobol_sampler.sample(problem, base_samples, calc_second_order=second_order, seed=seed)
    samples = [dict(zip(problem["names"], map(float, row))) for row in rows]
    arguments = (template, quantities, failure, checkpoint_times, list(checkpoint_quantities))
    outputs, checkpoints = [], []
    for index, result in enumerate(evaluate_all(evaluate_sobol, arguments, samples, workers)):
        if not result["success"]:
            raise RuntimeError(f"Sobol sample {index} failed: {result['error']}")
        outputs.append(result["output"])
        checkpoints.append(result["checkpoints"])
        progress(index + 1, len(samples))

    def analyze(values):
        values = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(values)) or np.ptp(values) == 0:
            return None # undefined: non-finite or constant output
        return sobol_analyzer.analyze(problem, values, calc_second_order=second_order,
                                      print_to_console=False, seed=seed)

    analyzed = list(quantities)
    if failure is not None and failure["mode"] == "until_first_failure":
        analyzed += ["capped_time_to_failure_hr", "failure_by_cap"]
    elif failure is not None:
        analyzed += [f"failure_time_{c['name']}" for c in failure["criteria"]] + ["failure_time_net"]
    indices = {quantity: analyze([output[quantity] for output in outputs])
               for quantity in dict.fromkeys(analyzed)}
    checkpoint_values, checkpoint_indices = {}, {}
    if checkpoint_times is not None:
        for quantity in checkpoints[0]:
            matrix = np.asarray([row[quantity] for row in checkpoints])
            checkpoint_values[quantity] = matrix
            checkpoint_indices[quantity] = [analyze(matrix[:, j]) for j in range(len(checkpoint_times))]
    return (problem, rows, outputs, indices,
            checkpoint_times, checkpoint_values, checkpoint_indices)
