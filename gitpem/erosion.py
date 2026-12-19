"""Beamlet current, CEX generation, sputtering, and grid erosion."""
import numpy as np
from scipy.constants import Avogadro, Boltzmann, elementary_charge
from scipy.optimize import brentq

from .backstreaming import eff_grid_gap, j_CL
from .charge_exchange import effective_cross_sections, effective_double_cross_sections
from .presheath import presheath_state
from .sputtering import (make_yield_function, select_compound, select_volatile,
                         sputter_parameters, volatile_sputter_yield)

BOHM_SHEATH_DENSITY_COEFFICIENT = 0.606
SECONDS_PER_KHR = 3.6e6


## Beamlet current ##
def bohm_ion_current_density(thruster, throttle, ion_density_fractions=None, presheath_velocities=None):
    ''' Multispecies Bohm ion-current density before grid optics, A/m2 '''
    if ion_density_fractions is None or presheath_velocities is None:
        ion_density_fractions, _, presheath_velocities = presheath_state(thruster.propellant,
                                                                         throttle.discharge)
    charge_weighted_velocity = sum(item.species.charge
                                   * ion_density_fractions[item.species.name]
                                   * presheath_velocities[item.species.name]
                                   for item in thruster.propellant)
    return float(BOHM_SHEATH_DENSITY_COEFFICIENT * elementary_charge
                 * throttle.discharge.ion_density * charge_weighted_velocity)

def bohm_beamlet_current(thruster, throttle):
    ''' Screen-transmitted Bohm ion current of one circular cell, A '''
    current_density = bohm_ion_current_density(thruster, throttle)
    cell_radius_m = 0.5 * thruster.optics.aperture_spacing * 1e-3
    collection_area_m2 = np.pi * cell_radius_m**2
    return float(thruster.screen.ion_transparency * collection_area_m2 * current_density)


## Throttle-point preparation ##
def species_yields(thruster, species, energies, presheath_velocity):
    ''' Physical and volatile yields of one species on each surface.
        Returns {surface: (single, double)} for physical and volatile yields. '''
    settings = thruster.settings
    throttle = thruster.throttle
    n = species.atoms_per_particle
    presheath_energy = 0.5 * species.particle_mass * presheath_velocity ** 2 / elementary_charge
    surfaces = {
        "aperture": (thruster.accel, species.charge * energies["impingement"],
                     2 * species.charge * energies["impingement"]),
        "face": (thruster.accel, species.charge * energies["face"],
                 2 * species.charge * energies["face"]),
        "screen": (thruster.screen, presheath_energy + species.charge * throttle.discharge.potential,
                   presheath_energy + 2 * species.charge * throttle.discharge.potential),
    }
    physical, volatile = {}, {}
    for surface, (grid, E1, E2) in surfaces.items():
        fit = sputter_parameters(species, grid.material)
        yield_function = make_yield_function(species, grid.material,
                                             select_compound(thruster.propellant, grid.material),
                                             grid.theta_compound, fit)
        volatile_fit = select_volatile(thruster.propellant, species, grid.material)
        if volatile_fit is None:
            stoichiometric_yield = 0.0
        else:
            product = volatile_fit["product"]
            stoichiometric_yield = product.target_atoms_per_molecule / product.incident_ions_per_molecule
        physical[surface] = tuple(n * yield_function(E / n) * settings.sputter_yield_multiplier
                                  for E in (E1, E2))
        volatile[surface] = tuple(volatile_sputter_yield(E / n, stoichiometric_yield,
                                                         fit.threshold_energy, settings.chem_Ec,
                                                         settings.alpha_chem_th, fit=volatile_fit)
                                  * settings.sputter_yield_multiplier
                                  for E in (E1, E2))
    return physical, volatile

def prepare_throttle_point(thruster, beamlet_anchor):
    ''' Quantities that stay fixed during one mission segment '''
    throttle = thruster.throttle
    settings = thruster.settings

    collision_energy = settings.cex_collision_energy
    if collision_energy is None:
        collision_energy = 0.75 * (throttle.beam_voltage - throttle.accel_voltage)
    impingement_energy = throttle.beam_voltage - throttle.accel_voltage - collision_energy
    face_energy = abs(throttle.plume.potential - throttle.accel_voltage)

    ion_fractions, current_fractions, velocities = presheath_state(thruster.propellant,
                                                                   throttle.discharge)
    plasma_current_density = bohm_ion_current_density(thruster, throttle, ion_fractions, velocities)
    cell_area_m2 = np.pi * (0.5 * thruster.optics.aperture_spacing * 1e-3)**2
    bohm_current = plasma_current_density * cell_area_m2
    # The nominal beamlet current (the anchor, set when the simulation is built)
    # scales with the Bohm current density relative to its nominal value.
    nominal_current, nominal_plasma_current_density = beamlet_anchor
    beamlet_current = nominal_current * plasma_current_density / nominal_plasma_current_density

    # Cross sections at the inter-grid (aperture) and near-plume (face) energies
    names = [item.species.name for item in thruster.propellant]
    charges = {item.species.name: item.species.charge for item in thruster.propellant}
    aperture_E = {n: charges[n] * collision_energy for n in names}
    face_E     = {n: charges[n] * throttle.beam_voltage for n in names}
    aperture_E2 = {n: 2 * charges[n] * collision_energy for n in names}
    face_E2     = {n: 2 * charges[n] * throttle.beam_voltage for n in names}

    yields, volatile_yields = {}, {}
    energies = {"impingement": impingement_energy, "face": face_energy}
    for item in thruster.propellant:
        name = item.species.name
        yields[name], volatile_yields[name] = species_yields(thruster, item.species, energies,
                                                             velocities[name])

    prepared = {
        "beamlet_current": beamlet_current,
        "screen_intercepted_current": max(bohm_current - beamlet_current, 0.0),
        "current_density_fractions": current_fractions,
        "aperture_cross_sections": effective_cross_sections(thruster.propellant, aperture_E, settings),
        "face_cross_sections": effective_cross_sections(thruster.propellant, face_E, settings),
        "aperture_double_cross_sections": effective_double_cross_sections(thruster.propellant, aperture_E2, settings),
        "face_double_cross_sections": effective_double_cross_sections(thruster.propellant, face_E2, settings),
        "yields": yields,
        "volatile_yields": volatile_yields,
    }
    refresh_geometry_dependent_quantities(thruster, prepared)
    return prepared

def refresh_geometry_dependent_quantities(thruster, prepared):
    ''' Effective gap and Child-Langmuir normalization change as the grids erode '''
    optics   = thruster.optics
    throttle = thruster.throttle
    effective_gap = eff_grid_gap(optics.grid_gap * 1e-3,
                                 thruster.screen.thickness * 1e-3,
                                 2 * thruster.screen.radius * 1e-3)
    screen_area = 2 * np.pi * (thruster.screen.radius * 1e-3) ** 2
    child_langmuir = j_CL(thruster.propellant.atomic_mass,
                          throttle.beam_voltage - throttle.accel_voltage,
                          effective_gap)
    prepared["normalized_current_density"] = float(
        prepared["beamlet_current"] / (screen_area * float(child_langmuir)))


## Neutral density ##
def discharge_leakage_neutral_density(thruster):
    ''' Thermal discharge neutrals transmitted through the minimum accel aperture,
        spread over the aperture cell, m-3 '''
    temperature    = thruster.settings.neutral_gas_temperature
    thermal_speed  = np.sqrt(8 * Boltzmann * temperature / (np.pi * thruster.propellant.particle_mass))
    downstream_speed = thermal_speed / 2
    minimum_radius = min(thruster.accel.upstream_radius, thruster.accel.downstream_radius) * 1e-3
    aperture_area  = np.pi * minimum_radius**2
    cell_area      = np.pi * (thruster.optics.aperture_spacing * 1e-3 / 2) ** 2
    leaked_rate    = (0.25 * thruster.throttle.discharge.neutral_density * thermal_speed
                      * aperture_area * thruster.settings.neutral_clausing_factor)
    return float(leaked_rate / (downstream_speed * cell_area))

def near_plume_neutral_density(thruster, environment):
    return discharge_leakage_neutral_density(thruster) + environment.neutral_density


## Charge-state sputtering corrections ##
def cex_sputter_rate(cex_rate, double_single_ratio, single_yield, double_yield,
                     single_cross_section, double_cross_section):
    ''' Original sigma++/sigma+ sputtering correction '''
    if single_cross_section <= 0:
        if cex_rate == 0:
            return 0.0
        raise ValueError("Single-transfer CEX cross section must be positive")
    double_correction = ((double_single_ratio / 2)
                         * (double_cross_section / single_cross_section) * double_yield)
    return cex_rate / (1 + double_single_ratio) * (single_yield + double_correction)

def direct_sputter_rate(incident_rate, double_single_ratio, single_yield, double_yield):
    ''' Direct-ion charge weighting '''
    return incident_rate / (1 + double_single_ratio) * (single_yield + 0.5 * double_single_ratio * double_yield)


## Accelerator grid geometry ##
def accelerator_solid_volume(thickness, upstream, downstream, spacing, aperture_count):
    ''' Solid volume, mm3, for circular cells with frustum apertures '''
    aperture_area = np.pi * (upstream**2 + upstream * downstream + downstream**2) / 3.0
    solid_area = np.maximum(np.pi * (spacing / 2.0)**2 - aperture_area, 0.0)
    return aperture_count * thickness * solid_area

def screen_solid_volume(thickness, radius, spacing, aperture_count):
    ''' Solid volume, mm3, for circular cells with cylindrical apertures '''
    return aperture_count * thickness * np.pi * np.maximum((spacing / 2.0)**2 - radius**2, 0.0)

def conditional_impingement_fractions(downstream, upstream, cell_radius, kappa_cex_np=1.0):
    ''' Split grid-impinging near-plume ions between the downstream face and the
        visible barrel wall by projected area. kappa_cex_np weights the wall
        projection for electric-field focusing; 1 is purely geometric. '''
    d = np.clip(downstream, 0, cell_radius)
    u = np.clip(upstream, 0, cell_radius)
    face_projection = max(cell_radius*cell_radius - d*d, 0.0)
    focused_wall_projection = kappa_cex_np * max(d*d - u*u, 0.0)
    total_projection = face_projection + focused_wall_projection
    if total_projection <= 0.0:
        return 0.0, 0.0
    return face_projection / total_projection, focused_wall_projection / total_projection

def recede_accelerator(d, u, thickness, cell_radius, split, wall_volume, face_volume):
    ''' Move the tapered barrel wall, then the downstream face, conserving volume.
        Returns new (downstream, upstream, thickness) and the unclamped wall radii
        so the simulation can find where the aperture reaches the cell boundary.
        Negative volumes are net deposition. '''
    sd, su = split
    if thickness <= 0:
        raise ValueError('Recession requires positive thickness')
    a = np.pi * thickness / 3 * (sd*sd + sd*su + su*su)
    b = np.pi * thickness / 3 * ((2*d+u)*sd + (d+2*u)*su)
    discriminant = b*b + 4*a*wall_volume
    if discriminant < 0:
        raise ValueError('Wall deposition exceeds the available aperture volume')
    increment = 0.0 if wall_volume == 0 else 2*wall_volume / (b + np.sqrt(discriminant))
    unclamped_wall_radii = np.array([d + sd*increment, u + su*increment])
    if np.any(unclamped_wall_radii < 0):
        raise ValueError('Wall deposition would close the accelerator aperture')
    d, u = np.minimum(unclamped_wall_radii, cell_radius)
    slope = (d-u) / thickness

    def slice_volume(depth):
        # Integral pi [R^2 - (d - slope*z)^2] dz from downstream
        return np.pi * ((cell_radius**2-d*d)*depth + d*slope*depth**2 - slope*slope*depth**3/3)

    depth = 0.0
    available = slice_volume(thickness)
    if face_volume > 0 and available > 0:
        if face_volume < available:
            depth = brentq(lambda h: slice_volume(h)-face_volume, 0, thickness, xtol=1e-14)
        else:
            # Overstep kept for the simulation's terminal interpolation
            depth = thickness * (face_volume / available)
    elif face_volume < 0:
        face_area = np.pi * max(cell_radius**2 - d*d, 0.0)
        if face_area <= 0:
            raise ValueError('Face deposition requires a nonzero face area')
        lower = -max(abs(face_volume) / face_area, thickness * 1e-9)
        while slice_volume(lower) > face_volume:
            lower *= 2
            if d - slope * lower >= cell_radius:
                raise ValueError('Face deposition exceeds the available face geometry')
        depth = brentq(lambda h: slice_volume(h)-face_volume, lower, 0, xtol=1e-14)
    new_d = d - slope * min(depth, thickness)
    return float(new_d), float(u), float(thickness-depth), unclamped_wall_radii


## Grid erosion ##
def erode_grids(thruster, environment, prepared, dt):
    ''' Erode both grids over dt [khr] '''
    target_state = update_beam_target(thruster, environment, prepared, dt)
    values = erode(thruster, environment, prepared, dt, target_state)
    values.update(target_state)
    return values

def erode(thruster, environment, prepared, dt, target_state):
    throttle = thruster.throttle
    optics   = thruster.optics
    accel    = thruster.accel
    screen   = thruster.screen
    settings = thruster.settings
    yields   = prepared["yields"]
    vyields  = prepared["volatile_yields"]
    if throttle.double_single_ratio < 0:
        raise ValueError("double_single_ratio cannot be negative")
    ratios = {item.species.name: throttle.double_single_ratio if item.species.supports_double_charge else 0.0
              for item in thruster.propellant}

    # CEX generation in the inter-grid region (aperture) and near plume (face)
    beamlet_length = (optics.grid_gap + accel.thickness) * 1e-3
    near_plume_length = throttle.plume.near_plume_length * 1e-3
    near_plume_density = near_plume_neutral_density(thruster, environment)
    aperture_cex_rates, face_cex_rates = {}, {}
    for item in thruster.propellant:
        species = item.species
        name = species.name
        species_current = prepared["beamlet_current"] * prepared["current_density_fractions"][name]
        aperture_cex_rates[name] = (settings.alpha_cex_ig * species_current
                                    * throttle.discharge.neutral_density
                                    * prepared["aperture_cross_sections"][name]
                                    * beamlet_length / (species.charge * elementary_charge))
        face_cex_rates[name] = (settings.alpha_cex_np * species_current
                                * near_plume_density
                                * prepared["face_cross_sections"][name]
                                * near_plume_length / (species.charge * elementary_charge))

    def sputter_sum(rates, surface, yield_table, region):
        return sum(cex_sputter_rate(rates[n], ratios[n],
                                    yield_table[n][surface][0], yield_table[n][surface][1],
                                    prepared[f"{region}_cross_sections"][n],
                                    prepared[f"{region}_double_cross_sections"][n])
                   for n in rates)

    intergrid_physical  = sputter_sum(aperture_cex_rates, "aperture", yields, "aperture")
    intergrid_volatile  = sputter_sum(aperture_cex_rates, "aperture", vyields, "aperture")
    near_plume_physical = sputter_sum(face_cex_rates, "face", yields, "face")
    near_plume_volatile = sputter_sum(face_cex_rates, "face", vyields, "face")

    # Route each CEX source to the barrel (aperture) and downstream face
    gridlet_radius = optics.aperture_spacing / 2
    if settings.kappa_cex_ig is None:
        face_fraction, wall_fraction = conditional_impingement_fractions(
            accel.downstream_radius, accel.upstream_radius, gridlet_radius, settings.kappa_cex_np)
        aperture_physical_raw = intergrid_physical + wall_fraction * near_plume_physical
        aperture_volatile_raw = intergrid_volatile + wall_fraction * near_plume_volatile
        face_physical_raw = face_fraction * near_plume_physical
        face_volatile_raw = face_fraction * near_plume_volatile
    else:
        k_ig, k_np = settings.kappa_cex_ig, settings.kappa_cex_np
        aperture_physical_raw = k_ig * intergrid_physical + (1.0 - k_np) * near_plume_physical
        aperture_volatile_raw = k_ig * intergrid_volatile + (1.0 - k_np) * near_plume_volatile
        face_physical_raw = (1.0 - k_ig) * intergrid_physical + k_np * near_plume_physical
        face_volatile_raw = (1.0 - k_ig) * intergrid_volatile + k_np * near_plume_volatile
    aperture_raw = aperture_physical_raw + aperture_volatile_raw
    face_raw = face_physical_raw + face_volatile_raw

    # Target-atom backflux passivates the accel grid. It reaches the face and
    # only the axial projection of a downstream-widening barrel.
    aperture_area_m2 = np.pi * max(accel.downstream_radius**2 - accel.upstream_radius**2, 0.0) * 1e-6
    face_area_mm2 = np.pi * max(gridlet_radius**2 - accel.downstream_radius**2, 0.0)
    target_atom_flux = target_state["kinetic_target_atom_backflux"]
    removal_yield = environment.beam_target.deposit_material_yield
    aperture_coverage = max(target_atom_flux * aperture_area_m2
                            / max(aperture_raw * removal_yield, 1e-300), 0.0)
    if face_area_mm2 > 0:
        face_coverage = max(target_atom_flux * face_area_mm2 * 1e-6
                            / max(face_raw * removal_yield, 1e-300), 0.0)
    else:
        face_coverage = 0.0
    aperture_rate          = aperture_raw * (1 - aperture_coverage)
    aperture_physical_rate = aperture_physical_raw * (1 - aperture_coverage)
    aperture_volatile_rate = aperture_volatile_raw * (1 - aperture_coverage)
    face_rate          = face_raw * (1 - face_coverage) if face_area_mm2 > 0 else 0.0
    face_physical_rate = face_physical_raw * (1 - face_coverage) if face_area_mm2 > 0 else 0.0
    face_volatile_rate = face_volatile_raw * (1 - face_coverage) if face_area_mm2 > 0 else 0.0

    atom_mass_g = accel.material.atomic_mass / Avogadro
    aperture_volume_mm3 = aperture_rate * atom_mass_g * SECONDS_PER_KHR * dt / accel.material.density
    face_volume_mm3 = face_rate * atom_mass_g * SECONDS_PER_KHR * dt / accel.material.density
    (accel.downstream_radius, accel.upstream_radius, accel.thickness,
     unclamped_radii) = recede_accelerator(accel.downstream_radius, accel.upstream_radius,
                                           accel.thickness, gridlet_radius, accel.sputter_split,
                                           aperture_volume_mm3, face_volume_mm3)

    # Screen: residual cell ion current spread over the solid face
    screen_area_m2 = np.pi * max((optics.aperture_spacing / 2)**2 - screen.radius**2, 0.0) * 1e-6
    screen_current_density = (prepared["screen_intercepted_current"] / screen_area_m2
                              if screen_area_m2 > 0.0 else 0.0)
    screen_physical_flux = 0.0
    screen_volatile_flux = 0.0
    for item in thruster.propellant:
        species = item.species
        n = species.name
        ion_flux = (screen_current_density * prepared["current_density_fractions"][n]
                    / (species.charge * elementary_charge))
        screen_physical_flux += direct_sputter_rate(ion_flux, ratios[n], *yields[n]["screen"])
        screen_volatile_flux += direct_sputter_rate(ion_flux, ratios[n], *vyields[n]["screen"])
    screen_flux = screen_physical_flux + screen_volatile_flux
    screen_atom_mass_g = screen.material.atomic_mass / Avogadro
    screen_thickness_rate = screen_flux * screen_atom_mass_g / (screen.material.density * 1e9)
    screen.thickness -= screen_thickness_rate * 1e3 * SECONDS_PER_KHR * dt

    # Mass loss, mg
    N = optics.number_of_apertures
    def accel_mass(rate):
        return N * rate * atom_mass_g * SECONDS_PER_KHR * 1e3 * dt
    def screen_mass(flux):
        return flux * screen_area_m2 * N * screen_atom_mass_g * SECONDS_PER_KHR * 1e3 * dt

    intergrid_cex_current = float(N * elementary_charge * sum(
        aperture_cex_rates[item.species.name] * item.species.charge for item in thruster.propellant))
    near_plume_cex_current = float(N * elementary_charge * sum(
        face_cex_rates[item.species.name] * item.species.charge for item in thruster.propellant))
    if settings.kappa_cex_ig is None:
        aperture_current = intergrid_cex_current + wall_fraction * near_plume_cex_current
        face_current = face_fraction * near_plume_cex_current
    else:
        aperture_current = k_ig * intergrid_cex_current + (1.0 - k_np) * near_plume_cex_current
        face_current = (1.0 - k_ig) * intergrid_cex_current + k_np * near_plume_cex_current

    return {
        "aperture_mass_loss": float(accel_mass(aperture_rate)),
        "face_mass_loss": float(accel_mass(face_rate)),
        "aperture_physical_mass_loss": float(accel_mass(aperture_physical_rate)),
        "aperture_volatile_mass_loss": float(accel_mass(aperture_volatile_rate)),
        "face_physical_mass_loss": float(accel_mass(face_physical_rate)),
        "face_volatile_mass_loss": float(accel_mass(face_volatile_rate)),
        "screen_mass_loss": float(screen_mass(screen_flux)),
        "screen_physical_mass_loss": float(screen_mass(screen_physical_flux)),
        "screen_volatile_mass_loss": float(screen_mass(screen_volatile_flux)),
        "aperture_current": float(aperture_current),
        "face_current": float(face_current),
        "intergrid_cex_current": intergrid_cex_current,
        "near_plume_cex_current": near_plume_cex_current,
        "aperture_target_coverage": float(aperture_coverage),
        "face_target_coverage": float(face_coverage),
        "unclamped_downstream_radius": float(unclamped_radii[0]),
        "unclamped_upstream_radius": float(unclamped_radii[1]),
    }


## Beam target ##
def calculate_backflux_area(divergence_angle, thruster_major_radius, wall_distance):
    theta_rad = divergence_angle * np.pi / 180
    R_cbs = 2 * wall_distance * np.tan(theta_rad) + thruster_major_radius
    return np.pi * R_cbs**2

def update_beam_target(thruster, environment, prepared, dt):
    ''' Beam-target sputtering. Kinetic target atoms return to the grids as
        backflux; volatile molecules are recorded as facility gas sources. '''
    target   = environment.beam_target
    throttle = thruster.throttle
    settings = thruster.settings
    if throttle.double_single_ratio < 0:
        raise ValueError("double_single_ratio cannot be negative")
    kinetic_rate = 0.0
    volatile_atom_rate = 0.0
    volatile_rates = {}
    for item in thruster.propellant:
        species = item.species
        ratio = throttle.double_single_ratio if species.supports_double_charge else 0.0
        species_current = throttle.beam_current * prepared["current_density_fractions"][species.name]
        projectile_rate = species_current / (species.charge * elementary_charge)
        n = species.atoms_per_particle
        fit = sputter_parameters(species, target.material)

        Y1 = n * float(fit.calculate_yield(species.charge * throttle.beam_voltage / n))
        Y2 = n * float(fit.calculate_yield(2 * species.charge * throttle.beam_voltage / n))
        Y1 *= settings.sputter_yield_multiplier
        Y2 *= settings.sputter_yield_multiplier
        kinetic_rate += direct_sputter_rate(projectile_rate, ratio, Y1, Y2)

        volatile_fit = select_volatile(thruster.propellant, species, target.material)
        if volatile_fit is not None:
            product = volatile_fit["product"]
            stoichiometric_yield = product.target_atoms_per_molecule / product.incident_ions_per_molecule
            V1, V2 = (volatile_sputter_yield(E, stoichiometric_yield, fit.threshold_energy,
                                             settings.chem_Ec, settings.alpha_chem_th, fit=volatile_fit)
                      * settings.sputter_yield_multiplier
                      for E in (species.charge * throttle.beam_voltage / n,
                                2 * species.charge * throttle.beam_voltage / n))
            product_rate = direct_sputter_rate(projectile_rate, ratio, V1, V2)
            volatile_atom_rate += product_rate * product.target_atoms_per_molecule
            volatile_rates[product.name] = volatile_rates.get(product.name, 0.0) + product_rate

    backflux_area = calculate_backflux_area(throttle.plume.divergence_angle,
                                            thruster.optics.major_radius,
                                            environment.wall_distance)
    # alpha_I_beam: plume-gradient and sputtering corrections to the ballistic backflux
    backflux = settings.alpha_I_beam * kinetic_rate / backflux_area
    target.record(kinetic_rate, volatile_atom_rate, backflux, volatile_rates, dt * 3.6e6)
    return {
        "kinetic_target_atom_rate": float(kinetic_rate),
        "volatile_target_atom_rate": float(volatile_atom_rate),
        "total_target_atom_loss_rate": float(kinetic_rate + volatile_atom_rate),
        "kinetic_target_atom_backflux": float(backflux),
        "volatile_generation_rate": float(sum(volatile_rates.values())),
    }
