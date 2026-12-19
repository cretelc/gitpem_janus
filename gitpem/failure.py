"""Failure criteria, the first-failure monitor and first-passage failure times.

A criteria file holds a catalog of named criteria, a list of device criteria
and named profiles. A profile's criteria plus the device criteria, the ones
marked enabled, are checked. A criterion compares one history quantity (after
its metric) with a threshold:
  absolute_value                               |value|
  identity, raw_value                          value
  fraction_of_initial_value_remaining          value / reference
  fraction_of_initial_mass_lost                value / reference
  minimum_fraction_of_aperture_half_spacing    min(value, secondary) / reference

Modes:
  capped              run the whole mission; a run with no failure reports the mission length
  observed            run the whole mission; a run with no failure reports NaN
  until_first_failure stop each run at its first failure; a run with no failure
                      reports safety_cap_khr as its capped lifetime
"""
import json

import numpy as np

MODES = ("capped", "observed", "until_first_failure")
METRICS = ("absolute_value", "identity", "raw_value", "fraction_of_initial_value_remaining",
           "fraction_of_initial_mass_lost", "minimum_fraction_of_aperture_half_spacing")
RELATIVE_METRICS = METRICS[3:]


## Settings ##
def load_criteria(path, profile):
    ''' Enabled criteria of one profile plus the device criteria, each with "name" '''
    with open(path, encoding="utf-8") as stream:
        document = json.load(stream)
    if profile not in document["profiles"]:
        raise KeyError(f"Failure profile {profile!r} is not in {path}")
    names = list(dict.fromkeys(document["profiles"][profile]["criteria"]
                               + document.get("device_criteria", [])))
    criteria = [{"name": name, **document["criteria_catalog"][name]} for name in names
                if document["criteria_catalog"][name].get("enabled", True)]
    if not criteria:
        raise ValueError(f"Failure profile {profile!r} has no enabled criteria")
    for criterion in criteria:
        if criterion["operator"] not in (">=", "<=") or not np.isfinite(criterion["threshold"]):
            raise ValueError(f"{criterion['name']}: needs a finite threshold and >= or <=")
        if criterion["metric"] not in METRICS:
            raise ValueError(f"{criterion['name']}: unsupported metric {criterion['metric']!r}")
    return criteria, document["profiles"][profile]

def load_failure_settings(path, profile, mode, safety_cap_khr=None):
    ''' {"mode", "safety_cap_khr", "criteria": [criterion with "name"]} '''
    criteria, _ = load_criteria(path, profile)
    if mode not in MODES:
        raise ValueError(f"failure mode must be one of {MODES}")
    if mode == "until_first_failure" and not (safety_cap_khr and np.isfinite(safety_cap_khr)
                                              and safety_cap_khr > 0):
        raise ValueError("until_first_failure needs a positive safety_cap_khr")
    return {"mode": mode, "safety_cap_khr": safety_cap_khr, "criteria": criteria}

def initial_references(simulation):
    ''' Beginning-of-life values that relative metrics divide by '''
    optics, accel, screen = simulation.thruster.optics, simulation.thruster.accel, simulation.thruster.screen
    cell_area = np.pi * (optics.aperture_spacing / 2.0) ** 2
    aperture_volume = np.pi * accel.thickness / 3.0 * (
        accel.downstream_radius**2 + accel.downstream_radius * accel.upstream_radius
        + accel.upstream_radius**2)
    accel_volume = optics.number_of_apertures * max(cell_area * accel.thickness - aperture_volume, 0.0)
    screen_volume = optics.number_of_apertures * max(cell_area - np.pi * screen.radius**2,
                                                     0.0) * screen.thickness
    return {"initial_accelerator_grid_thickness": accel.thickness,
            "initial_screen_grid_thickness": screen.thickness,
            "initial_accelerator_grid_mass": accel_volume * accel.material.density * 1000.0,
            "initial_screen_grid_mass": screen_volume * screen.material.density * 1000.0,
            "maximum_accelerator_aperture_radius": optics.aperture_spacing / 2}


## Criteria ##
def metric_values(data, criterion, references, index=slice(None)):
    value = np.asarray(data[criterion["source_quantity"]], dtype=float)[index]
    metric = criterion["metric"]
    if metric == "absolute_value":
        value = np.abs(value)
    elif metric == "minimum_fraction_of_aperture_half_spacing":
        value = np.minimum(value, np.asarray(data[criterion["secondary_source_quantity"]],
                                             dtype=float)[index])
    if metric in RELATIVE_METRICS:
        reference = criterion.get("reference_value", references.get(criterion.get("reference")))
        if reference is None or reference <= 0:
            raise ValueError(f"Invalid failure reference for {criterion['name']}")
        value = value / reference
    return value

def margin(value, criterion):
    ''' Distance past the threshold: >= 0 means failed '''
    return value - criterion["threshold"] if criterion["operator"] == ">=" else criterion["threshold"] - value


class FirstFailureMonitor:
    ''' Checks each saved state and interpolates the earliest crossing '''
    def __init__(self, settings, references):
        self.criteria = settings["criteria"]
        self.references = references
        self.previous_time = None
        self.previous_margins = {}

    def observe(self, results, time=None):
        ''' (crossing time in khr, criterion name) of the earliest failure, or None '''
        time = float(results.data["time"][-1]) if time is None else float(time)
        events, margins = [], {}
        for criterion in self.criteria:
            value = float(metric_values(results.data, criterion, self.references, -1))
            current = margin(value, criterion) if np.isfinite(value) else np.nan
            margins[criterion["name"]] = current
            if not np.isfinite(current) or current < 0:
                continue
            previous = self.previous_margins.get(criterion["name"])
            crossing = time
            if (self.previous_time is not None and previous is not None and np.isfinite(previous)
                    and previous < 0 and current != previous):
                crossing = self.previous_time + -previous / (current - previous) * (time - self.previous_time)
            events.append((float(crossing), criterion["name"]))
        self.previous_time = time
        self.previous_margins = margins
        return min(events) if events else None


## First-passage times from a full history (capped and observed modes) ##
def failure_time_outputs(results, settings, references, horizon, termination_time=None):
    ''' failure_time_<criterion> and failure_time_net, each with a _status of
        event, horizon_censored or unobserved. Padded states after a
        termination never count as survival. '''
    data = results.data
    times = np.asarray(data["time"], dtype=float).copy()
    active = np.asarray(data["model_active"], dtype=bool)
    terminal = np.asarray(data["simulation_state"]) == "terminated"
    if termination_time is not None:
        times[terminal] = termination_time
    keep = active | terminal
    times = times[keep]
    capped = settings["mode"] == "capped"
    outcomes, observed_until = {}, {}
    for criterion in settings["criteria"]:
        name = criterion["name"]
        y = metric_values(data, criterion, references)[keep]
        m = margin(y, criterion)
        missing = np.flatnonzero(~np.isfinite(m))
        end = missing[0] - 1 if len(missing) else len(times) - 1
        observed_until[name] = times[end] if end >= 0 else -np.inf
        hits = np.flatnonzero(np.isfinite(m) & (m >= 0))
        if len(hits):
            i = hits[0]
            # A missing earlier state means the first crossing cannot be identified
            if not np.isfinite(m[:i+1]).all():
                outcomes[name] = (np.nan, "unobserved")
                continue
            t = times[i]
            if i and m[i-1] < 0:
                t = times[i-1] + (times[i] - times[i-1]) * (-m[i-1]) / (m[i] - m[i-1])
            outcomes[name] = (float(t), "event")
        elif len(times) and times[-1] >= horizon - 1e-8 and np.isfinite(y).all():
            outcomes[name] = (horizon if capped else np.nan, "horizon_censored")
        else:
            outcomes[name] = (np.nan, "unobserved")
    # The earliest event stands only if every unobserved criterion was observed up to it
    events = [value for value, status in outcomes.values() if status == "event"]
    earliest = min(events) if events else np.inf
    if any(status == "unobserved" and observed_until[name] < earliest
           for name, (_, status) in outcomes.items()):
        outcomes["net"] = (np.nan, "unobserved")
    elif events:
        outcomes["net"] = (earliest, "event")
    else:
        outcomes["net"] = (horizon if capped else np.nan, "horizon_censored")
    output = {}
    for name, (value, status) in outcomes.items():
        output[f"failure_time_{name}"] = value
        output[f"failure_time_{name}_status"] = status
    return output
