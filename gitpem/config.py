"""Build a simulation from a study file and the files it references.

Every nominal value lives in exactly one place:
  thruster file  -- grid geometry, grid materials, throttle table
  facility file  -- vacuum facility (or space)
  calibration    -- model closures and calibration factors
  failure        -- failure criteria and profiles (optional, Sobol only)
  uncertainty    -- distributions as widths around those nominal values
  study file     -- run settings, propellant, mission profile, and which of
                    the files above to use

A throttle-level value (any key in THROTTLE_KEYS) lives in either the thruster
file or the calibration file, never both. Within a file it may be given once
for all throttles and overridden per throttle: the thruster throttle table
overrides the thruster's top-level value, and a calibration throttle block
overrides the calibration "all" block.
"""
import json
import math
from pathlib import Path

from .failure import load_failure_settings
from .propellant import Propellant, SpeciesFraction, species_by_name
from .simulation import Simulation
from .thruster import (Accel, BeamTarget, Discharge, Environment, Optics, Plume, Screen,
                       Settings, Throttle, Thruster, material_by_name)

# config key -> (object on the Throttle, attribute)
THROTTLE_KEYS = {
    "beam_current": ("throttle", "beam_current"),
    "beamlet_current": ("throttle", "beamlet_current"),
    "beam_voltage": ("throttle", "beam_voltage"),
    "accel_voltage": ("throttle", "accel_voltage"),
    "double_single": ("throttle", "double_single_ratio"),
    "plume_potential": ("plume", "potential"),
    "plume_Te": ("plume", "electron_temperature"),
    "near_plume_electron_density": ("plume", "electron_density"),
    "divergence": ("plume", "divergence_angle"),
    "near_plume_length": ("plume", "near_plume_length"),
    "discharge_potential": ("discharge", "potential"),
    "discharge_ion_density": ("discharge", "ion_density"),
    "discharge_neutral_density": ("discharge", "neutral_density"),
    "discharge_Te": ("discharge", "electron_temperature"),
    "discharge_Ti": ("discharge", "ion_temperature"),
    **{name: ("settings", name) for name in Settings.__dataclass_fields__},
}

# Grid and thruster values, thruster file (eta_b1 and theta_compound in the calibration)
GRID_KEYS = ["grid_separation", "aperture_spacing", "thruster_major_radius", "num_apertures",
             "screen_radius", "screen_thickness", "screen_ion_transparency",
             "upstream_accel_radius", "downstream_accel_radius", "accel_thickness"]
CALIBRATION_GRID_KEYS = ["eta_b1", "theta_compound"]
CALIBRATION_METADATA = ["name", "thruster", "status", "description", "source", "revision_history"]
FACILITY_KEYS = ["facility_density", "wall_distance", "target_material", "deposit_material_yield"]


## Loading ##
def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)

def values_from(document):
    ''' Accept either {"key": value} or {"key": {"value": value, "unit": ...}} '''
    return {key: item["value"] if isinstance(item, dict) and "value" in item else item
            for key, item in document.items()}

def require(values, keys, label):
    missing = [key for key in keys if key not in values]
    if missing:
        raise KeyError(f"{label} is missing {missing}")


class Study:
    ''' A study file and the thruster, facility, calibration and uncertainty files it names. '''
    def __init__(self, path):
        self.path = Path(path)
        self.study = read_json(self.path)
        root = self.path.parent
        self.thruster_file = (root / self.study["thruster"]).resolve()
        self.facility_file = (root / self.study["facility"]).resolve()
        self.thruster_doc = read_json(self.thruster_file)
        self.facility = values_from(read_json(self.facility_file))
        self.uncertainty_file = None
        self.uncertainty = {}
        if self.study.get("uncertainty"):
            self.uncertainty_file = (root / self.study["uncertainty"]).resolve()
            self.uncertainty = read_json(self.uncertainty_file)
        self.run = self.study["run"]
        self.failure_file = None
        if self.run.get("failure"):
            self.failure_file = (root / self.run["failure"]["criteria"]).resolve()
        self.calibration_file = (root / self.study["calibration"]).resolve()
        calibration = read_json(self.calibration_file)
        self.calibration = {key: value for key, value in calibration.items()
                            if key not in CALIBRATION_METADATA}

    def failure_settings(self):
        ''' Failure criteria for the study's profile, or None '''
        if self.failure_file is None:
            return None
        failure = self.run["failure"]
        return load_failure_settings(self.failure_file, failure["profile"], failure["mode"],
                                     failure.get("safety_cap_khr"))

    def throttle_values(self, name):
        ''' Resolve every throttle-level value for one throttle, from exactly one place '''
        thruster_all = values_from({k: v for k, v in self.thruster_doc.items() if k in THROTTLE_KEYS})
        calibration_all = values_from({k: v for k, v in self.calibration.get("all", {}).items()
                                       if k not in CALIBRATION_GRID_KEYS})
        # Within a file the throttle block overrides the file-wide value
        sources = {
            "thruster file": {**thruster_all, **values_from(self.thruster_doc["throttles"][name])},
            "calibration file": {**calibration_all, **values_from(self.calibration.get(name, {}))},
        }
        values, origin = {}, {}
        for source, items in sources.items():
            for key, value in items.items():
                if key not in THROTTLE_KEYS:
                    raise KeyError(f"Unknown key {key!r} in {source} ({name})")
                if key in values:
                    raise ValueError(f"{key!r} for {name} is set in both the {origin[key]} "
                                     f"and the {source}; keep it in one file")
                values[key], origin[key] = value, source
        require(values, THROTTLE_KEYS, f"Throttle {name}")
        return values

    def make_throttle(self, name):
        values = self.throttle_values(name)
        parts = {"plume": {}, "discharge": {}, "settings": {}, "throttle": {}}
        for key, (part, attribute) in THROTTLE_KEYS.items():
            parts[part][attribute] = values[key]
        ionization_fractions = self.study["propellant"]["ionization_fractions"]
        return Throttle(name=name, plume=Plume(**parts["plume"]),
                        discharge=Discharge(**parts["discharge"],
                                            ionization_fractions=ionization_fractions),
                        settings=Settings(**parts["settings"]), **parts["throttle"])

    def make_propellant(self):
        doc = self.study["propellant"]
        composition = [SpeciesFraction(species_by_name(name), fraction)
                       for name, fraction in doc["composition"].items()]
        return Propellant(doc.get("name", "+".join(doc["composition"])), composition,
                          doc.get("compound_options"), doc.get("volatile_options"))

    def make_thruster(self):
        g = values_from(self.thruster_doc)
        c = self.calibration.get("all", {})
        known = set(GRID_KEYS) | set(THROTTLE_KEYS) | {"name", "description", "units", "screen_material",
                                                       "accel_material", "throttles"}
        unknown = set(g) - known
        if unknown:
            raise KeyError(f"Unknown keys in thruster file: {sorted(unknown)}")
        unknown = set(self.calibration) - set(self.thruster_doc["throttles"]) - {"all"}
        if unknown:
            raise KeyError(f"Calibration blocks {sorted(unknown)} are not throttles in the thruster file")
        require(g, GRID_KEYS + ["screen_material", "accel_material"], "Thruster file")
        require(c, CALIBRATION_GRID_KEYS, "Calibration 'all' block")
        screen = Screen(radius=g["screen_radius"],
                        thickness=g["screen_thickness"],
                        material=material_by_name(g["screen_material"]),
                        ion_transparency=g["screen_ion_transparency"],
                        theta_compound=c["theta_compound"])
        accel = Accel(downstream_radius=g["downstream_accel_radius"],
                      upstream_radius=g["upstream_accel_radius"],
                      thickness=g["accel_thickness"],
                      material=material_by_name(g["accel_material"]),
                      sputter_split=[c["eta_b1"], 1 - c["eta_b1"]],
                      theta_compound=c["theta_compound"])
        optics = Optics(accel_grid=accel, screen_grid=screen,
                        grid_gap=g["grid_separation"],
                        aperture_spacing=g["aperture_spacing"],
                        major_radius=g["thruster_major_radius"],
                        number_of_apertures=int(g["num_apertures"]))
        return Thruster(g.get("name", self.thruster_file.stem), optics, self.make_propellant())

    def make_environment(self):
        f = self.facility
        require(f, FACILITY_KEYS, "Facility file")
        # A null wall distance is space: the beam never reaches a wall.
        wall_distance = math.inf if f["wall_distance"] is None else f["wall_distance"]
        return Environment(name=f.get("name", self.facility_file.stem),
                           neutral_density=f["facility_density"],
                           wall_distance=wall_distance,
                           beam_target=BeamTarget(material_by_name(f["target_material"]),
                                                  f["deposit_material_yield"]))

    def make_simulation(self):
        # Each segment owns its throttle so sampled values can differ by segment
        mission = [(self.make_throttle(segment["throttle"]), segment["duration_khr"])
                   for segment in self.study["mission"]]
        return Simulation(self.make_thruster(), self.make_environment(), mission, self.run["dt_khr"])


## Parameters by config name, used by the uncertainty analyses ##
# A throttle-level parameter is drawn once per throttle level, and every
# mission segment at that throttle uses the same draw. Its sampled name is
# "key[throttle]", for example "cex_collision_energy[TH15]". Grid and facility
# parameters are drawn once per run.
GLOBAL_PARAMETERS = ["grid_separation", "aperture_spacing", "thruster_major_radius",
                     "screen_radius", "screen_thickness", "screen_ion_transparency",
                     "upstream_accel_radius", "downstream_accel_radius", "accel_radius",
                     "accel_thickness", "eta_b1", "theta_compound", "facility_density",
                     "wall_distance"]

def split_scope(name):
    ''' "TH15:alpha_cex_ig" -> ("TH15", "alpha_cex_ig") '''
    return tuple(name.split(":", 1)) if ":" in name else (None, name)

def expand(simulation, name):
    ''' Sampled names for one uncertainty entry: itself for a grid or facility
        parameter, or one per throttle level in the mission for a throttle-level one '''
    scope, key = split_scope(name)
    if key in GLOBAL_PARAMETERS:
        if scope is not None:
            raise ValueError(f"{key} is not a throttle-level value; remove {scope}:")
        return [key]
    if key not in THROTTLE_KEYS:
        raise KeyError(f"Unknown parameter {name!r}")
    throttles = list(dict.fromkeys(throttle.name for throttle, _ in simulation.mission))
    names = [f"{key}[{throttle}]" for throttle in throttles if scope is None or throttle == scope]
    if not names:
        raise KeyError(f"Throttle {scope!r} is not in the mission")
    return names

def parameter_targets(simulation, name):
    ''' (object, attribute) pairs changed by one sampled name '''
    thruster, accel, screen = simulation.thruster, simulation.thruster.accel, simulation.thruster.screen
    grid = {"grid_separation": [(thruster.optics, "grid_gap")],
            "aperture_spacing": [(thruster.optics, "aperture_spacing")],
            "thruster_major_radius": [(thruster.optics, "major_radius")],
            "screen_radius": [(screen, "radius")],
            "screen_thickness": [(screen, "thickness")],
            "screen_ion_transparency": [(screen, "ion_transparency")],
            "upstream_accel_radius": [(accel, "upstream_radius")],
            "downstream_accel_radius": [(accel, "downstream_radius")],
            "accel_radius": [(accel, "upstream_radius"), (accel, "downstream_radius")],
            "accel_thickness": [(accel, "thickness")],
            "theta_compound": [(accel, "theta_compound"), (screen, "theta_compound")],
            "facility_density": [(simulation.environment, "neutral_density")],
            "wall_distance": [(simulation.environment, "wall_distance")]}
    if name in grid:
        return grid[name]
    # One draw per throttle level, shared by every segment at that throttle
    key, throttle_name = name[:-1].split("[")
    part, attribute = THROTTLE_KEYS[key]
    return [(throttle if part == "throttle" else getattr(throttle, part), attribute)
            for throttle, _ in simulation.mission if throttle.name == throttle_name]

def get_nominal(simulation, name):
    accel = simulation.thruster.accel
    if name == "eta_b1":
        return accel.sputter_split[0]
    if name == "accel_radius":
        return 0.5 * (accel.downstream_radius + accel.upstream_radius)
    target, attribute = parameter_targets(simulation, name)[0]
    return getattr(target, attribute)

def set_parameter(simulation, name, value):
    if name == "eta_b1":
        simulation.thruster.accel.sputter_split = [value, 1 - value]
        return
    for target, attribute in parameter_targets(simulation, name):
        setattr(target, attribute, value)
