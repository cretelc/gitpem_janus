"""Time loop over the mission profile."""
import copy
import math

from .backstreaming import calculate_backstreaming_potential, calculate_beamlet_radius
from .erosion import (accelerator_solid_volume, bohm_beamlet_current, bohm_ion_current_density,
                      erode_grids, prepare_throttle_point, refresh_geometry_dependent_quantities,
                      screen_solid_volume)

# Rate and current outputs copied from the erosion step; zero at t = 0
STEP_OUTPUTS = {
    "ra_physical_mass_loss": "aperture_physical_mass_loss",
    "ra_volatile_mass_loss": "aperture_volatile_mass_loss",
    "ta_physical_mass_loss": "face_physical_mass_loss",
    "ta_volatile_mass_loss": "face_volatile_mass_loss",
    "screen_physical_mass_loss": "screen_physical_mass_loss",
    "screen_volatile_mass_loss": "screen_volatile_mass_loss",
}
RATE_OUTPUTS = ("kinetic_target_atom_rate", "volatile_target_atom_rate",
                "total_target_atom_loss_rate", "kinetic_target_atom_backflux",
                "volatile_generation_rate", "aperture_target_coverage", "face_target_coverage")


class Results:
    ''' Time histories, one list per output '''
    def __init__(self):
        self.data = {}
        self.initial_accel_mass_mg = None
        self.initial_screen_mass_mg = None

    def add(self, name, value):
        self.data.setdefault(name, []).append(value)

    def save(self, time, thruster, rb, vebs, totals, currents, beamlet_current=math.nan,
             model_active=True, state="active", termination_reason=""):
        accel, screen, optics = thruster.accel, thruster.screen, thruster.optics
        if self.initial_accel_mass_mg is None:
            self.initial_accel_mass_mg = accelerator_solid_volume(
                accel.thickness, accel.upstream_radius, accel.downstream_radius,
                optics.aperture_spacing, optics.number_of_apertures) * accel.material.density * 1000.0
            self.initial_screen_mass_mg = screen_solid_volume(
                screen.thickness, screen.radius, optics.aperture_spacing,
                optics.number_of_apertures) * screen.material.density * 1000.0
        self.add("time", time)
        self.add("downstream_accel_radius", accel.downstream_radius)
        self.add("upstream_accel_radius", accel.upstream_radius)
        self.add("accel_thickness", accel.thickness)
        self.add("screen_thickness", screen.thickness)
        d = self.data
        self.add("downstream_accel_radius_growth", accel.downstream_radius - d["downstream_accel_radius"][0])
        self.add("upstream_accel_radius_growth", accel.upstream_radius - d["upstream_accel_radius"][0])
        self.add("accel_thickness_loss", d["accel_thickness"][0] - accel.thickness)
        self.add("screen_thickness_loss", d["screen_thickness"][0] - screen.thickness)
        self.add("beamlet_current", beamlet_current)
        self.add("rb", rb)
        self.add("Vebs", vebs)
        accel_mass_loss = totals["aperture_mass_loss"] + totals["face_mass_loss"]
        self.add("ra_mass_loss", totals["aperture_mass_loss"])
        self.add("ta_mass_loss", totals["face_mass_loss"])
        self.add("accel_mass_loss", accel_mass_loss)
        self.add("accel_mass_loss_fraction", accel_mass_loss / self.initial_accel_mass_mg
                 if self.initial_accel_mass_mg > 0 else math.nan)
        self.add("screen_mass_loss", totals["screen_mass_loss"])
        self.add("screen_mass_loss_fraction", totals["screen_mass_loss"] / self.initial_screen_mass_mg
                 if self.initial_screen_mass_mg > 0 else math.nan)
        for name, key in STEP_OUTPUTS.items():
            self.add(name, totals[key])
        self.add("accel_aperture_current", currents["aperture_current"])
        self.add("accel_face_current", currents["face_current"])
        self.add("intergrid_cex_current", currents.get("intergrid_cex_current", currents["aperture_current"]))
        self.add("near_plume_cex_current", currents.get("near_plume_cex_current", currents["face_current"]))
        self.add("net_accel_current", currents["aperture_current"] + currents["face_current"])
        for name in RATE_OUTPUTS:
            self.add(name, currents.get(name, 0.0))
        self.add("model_active", int(model_active))
        self.add("simulation_state", state)
        self.add("termination_reason", termination_reason)


class Simulation:
    def __init__(self, thruster, environment, mission, dt):
        ''' mission: list of (Throttle, duration in khr). dt in khr. '''
        if dt <= 0:
            raise ValueError("dt must be greater than zero")
        self.thruster    = thruster
        self.environment = environment
        self.mission     = mission
        self.dt          = dt
        self.thruster.set_throttle(mission[0][0])
        # Nominal beamlet current and Bohm current density for each segment.
        # Sampled inputs scale the beamlet current relative to these.
        self.anchors = []
        for throttle, _ in mission:
            nominal = (bohm_beamlet_current(thruster, throttle) if throttle.beamlet_current is None
                       else float(throttle.beamlet_current))
            self.anchors.append((nominal, bohm_ion_current_density(thruster, throttle)))
        self.results = Results()
        self.time = 0.0
        self.mass_loss = {key: 0.0 for key in ("aperture_mass_loss", "face_mass_loss",
                                               "screen_mass_loss", *STEP_OUTPUTS.values())}
        self.status = "not_started"
        self.termination_reason = None
        self.termination_time = None
        # Optional FirstFailureMonitor: stops the run at the first failure
        self.failure_monitor = None
        self.first_failure_time_khr = None
        self.first_failure_mode = None

    def termination_crossing(self, before, values):
        ''' Earliest (step fraction, reason) at which a grid runs out or the
            aperture reaches the cell boundary, or None '''
        candidates = []
        for old, new, reason in ((before["accel_thickness"], self.thruster.accel.thickness,
                                  "accelerator_thickness_depleted"),
                                 (before["screen_thickness"], self.thruster.screen.thickness,
                                  "screen_thickness_depleted")):
            if old <= 0:
                candidates.append((0.0, reason))
            elif new <= 0:
                candidates.append((old / (old - new), reason))
        # Either vertex reaching the cell boundary ends the isolated-hole geometry
        gridlet_radius = self.thruster.optics.aperture_spacing / 2
        for vertex in ("downstream", "upstream"):
            old = before[f"{vertex}_radius"]
            new = values[f"unclamped_{vertex}_radius"]
            reason = f"accelerator_{vertex}_radius_limit"
            if old >= gridlet_radius:
                candidates.append((0.0, reason))
            elif new >= gridlet_radius and new > old:
                candidates.append(((gridlet_radius-old)/(new-old), reason))
        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])

    def first_failure(self, time=None):
        ''' Check the last saved state; on a failure, mark it and return True '''
        if self.failure_monitor is None:
            return False
        event = self.failure_monitor.observe(self.results, time)
        if event is None:
            return False
        self.first_failure_time_khr, self.first_failure_mode = event
        self.status = "terminated"
        self.termination_time = self.first_failure_time_khr
        self.termination_reason = f"first_failure:{self.first_failure_mode}"
        d = self.results.data
        d["model_active"][-1] = 0
        d["simulation_state"][-1] = "terminated"
        d["termination_reason"][-1] = self.termination_reason
        return True

    def pad_after_termination(self, mission_end_time):
        ''' Keep terminated runs on the common time grid '''
        remaining = mission_end_time - self.time
        if remaining <= 1e-12:
            return
        step_ratio = remaining / self.dt
        nearest_steps = round(step_ratio)
        # Floating-point residue can make an integral step count look slightly larger
        if math.isclose(step_ratio, nearest_steps, rel_tol=0.0, abs_tol=1e-7):
            step_count = int(nearest_steps)
        else:
            step_count = math.ceil(step_ratio)
        zero_currents = {"aperture_current": 0.0, "face_current": 0.0}
        padding_start = self.time
        for index in range(1, step_count + 1):
            self.time = (mission_end_time if index == step_count
                         else min(padding_start + index * self.dt, mission_end_time))
            self.results.save(self.time, self.thruster, math.nan, math.nan, self.mass_loss,
                              zero_currents, model_active=False, state="inactive",
                              termination_reason=self.termination_reason)

    def run(self):
        self.status = "running"
        thruster = self.thruster
        accel, screen = thruster.accel, thruster.screen
        mission_end_time = sum(duration for _, duration in self.mission)
        first_point = True
        for segment, (throttle, duration) in enumerate(self.mission):
            thruster.set_throttle(throttle)
            prepared = prepare_throttle_point(thruster, self.anchors[segment])

            if first_point:
                rb = calculate_beamlet_radius(thruster, prepared)
                vebs = calculate_backstreaming_potential(thruster, prepared, rb)
                if not math.isfinite(vebs):
                    raise FloatingPointError("Initial Vebs is not finite")
                self.results.save(self.time, thruster, rb, vebs, self.mass_loss,
                                  {"aperture_current": 0.0, "face_current": 0.0},
                                  beamlet_current=prepared["beamlet_current"])
                if self.first_failure():
                    return self.results
                first_point = False

            remaining = duration
            # Skip a final microscopic step left by repeated floating-point subtraction
            while remaining > max(1e-14, self.dt * 1e-7):
                step = min(self.dt, remaining)
                step_start_time = self.time
                before = {"downstream_radius": accel.downstream_radius,
                          "upstream_radius": accel.upstream_radius,
                          "accel_thickness": accel.thickness,
                          "screen_thickness": screen.thickness}
                target_before = copy.deepcopy(self.environment.beam_target)
                values = erode_grids(thruster, self.environment, prepared, step)
                termination = self.termination_crossing(before, values)
                actual_step = step
                if termination is not None:
                    # Redo the step up to the crossing and clamp to the boundary
                    fraction, reason = termination
                    fraction = min(max(float(fraction), 0.0), 1.0)
                    actual_step = step * fraction
                    if fraction < 1.0 - 1e-12:
                        accel.downstream_radius = before["downstream_radius"]
                        accel.upstream_radius = before["upstream_radius"]
                        accel.thickness = before["accel_thickness"]
                        screen.thickness = before["screen_thickness"]
                        self.environment.beam_target = target_before
                        values = erode_grids(thruster, self.environment, prepared, actual_step)
                    gridlet_radius = thruster.optics.aperture_spacing / 2
                    if reason == "accelerator_thickness_depleted":
                        accel.thickness = 0.0
                    elif reason == "screen_thickness_depleted":
                        screen.thickness = 0.0
                    elif reason == "accelerator_downstream_radius_limit":
                        accel.downstream_radius = gridlet_radius
                    elif reason == "accelerator_upstream_radius_limit":
                        accel.upstream_radius = gridlet_radius
                for key in self.mass_loss:
                    self.mass_loss[key] += values[key]
                # Histories stay on the requested time grid; the exact event time is kept separately
                self.time += step
                remaining -= step

                if termination is not None:
                    self.status = "terminated"
                    self.termination_reason = reason
                    self.termination_time = step_start_time + actual_step
                    self.results.save(self.time, thruster, math.nan, math.nan, self.mass_loss, values,
                                      beamlet_current=prepared["beamlet_current"], model_active=False,
                                      state="terminated", termination_reason=reason)
                    # A failure found at a grid termination is not padded
                    if self.first_failure(self.termination_time):
                        return self.results
                    self.pad_after_termination(mission_end_time)
                    return self.results

                refresh_geometry_dependent_quantities(thruster, prepared)
                rb = calculate_beamlet_radius(thruster, prepared)
                vebs = calculate_backstreaming_potential(thruster, prepared, rb)
                if not math.isfinite(vebs):
                    raise FloatingPointError(f"Vebs is not finite at time {self.time:.12g} khr")
                self.results.save(self.time, thruster, rb, vebs, self.mass_loss, values,
                                  beamlet_current=prepared["beamlet_current"])
                if self.first_failure():
                    return self.results
        self.status = "completed"
        return self.results
