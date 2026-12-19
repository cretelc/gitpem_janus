"""Two-species presheath calculations based on Baalrud (2015)."""

import numpy as np
from scipy.optimize import root
from scipy.special import wofz

from .propellant import AMU_TO_KG


def _thermal_velocity(temperature_ev, mass_amu):
    elementary_charge = 1.602176634e-19
    return np.sqrt(2 * temperature_ev * elementary_charge / (mass_amu * AMU_TO_KG))


def _sound_speed(temperature_ev, species):
    elementary_charge = 1.602176634e-19
    return np.sqrt(
        temperature_ev * species.charge * elementary_charge
        / species.particle_mass
    )


def _plasma_dispersion(argument):
    return 1j * np.sqrt(np.pi) * wofz(argument)


def _dispersion_derivative(argument):
    return -2.0 * (1.0 + argument * _plasma_dispersion(argument))


def _residual(unknowns, concentration, thermal_1, thermal_2, temperature_ratio):
    critical_velocity, omega = unknowns
    xi_1 = critical_velocity * (omega - 0.5) / thermal_1
    xi_2 = critical_velocity * (omega + 0.5) / thermal_2
    value = (
        concentration * _dispersion_derivative(xi_1)
        + (1.0 - concentration) * _dispersion_derivative(xi_2)
        - 2.0 * temperature_ratio
    )
    return [value.real, value.imag]


def _critical_velocity(concentration, electron_temperature, ion_temperature,
                       light_species, heavy_species):
    light_mass = light_species.atomic_mass
    heavy_mass = heavy_species.atomic_mass
    thermal_1 = _thermal_velocity(ion_temperature, light_mass)
    thermal_2 = _thermal_velocity(ion_temperature, heavy_mass)
    sound_1 = _sound_speed(electron_temperature, light_species)
    sound_2 = _sound_speed(electron_temperature, heavy_species)
    omega = -0.5 * (
        (np.sqrt(heavy_mass / light_mass) - 1)
        / (np.sqrt(heavy_mass / light_mass) + 1)
    )
    mixture_factor = 1.0 / np.sqrt(4.0 * concentration * (1.0 - concentration))
    initial_velocity = max(
        0.5 * abs(sound_1 - sound_2),
        0.5 * (thermal_1 + thermal_2) * mixture_factor,
    )
    solution = root(
        _residual,
        [initial_velocity, omega],
        args=(concentration, thermal_1, thermal_2,
              ion_temperature / electron_temperature),
    )
    if not solution.success:
        return np.inf, sound_1, sound_2
    return solution.x[0], sound_1, sound_2


def _physical_velocity_root(candidates, critical_velocity, sound_1, sound_2,
                            concentration):
    physical = []
    for candidate in candidates:
        if abs(candidate.imag) > 1e-6:
            continue
        velocity_2 = candidate.real
        velocity_1 = velocity_2 + critical_velocity
        if velocity_1 <= 0 or velocity_2 <= 0:
            continue
        residual = (
            concentration * sound_1**2 / velocity_1**2
            + (1.0 - concentration) * sound_2**2 / velocity_2**2
            - 1.0
        )
        physical.append((abs(residual), velocity_1, velocity_2))
    if not physical:
        raise RuntimeError("No physical two-species Bohm velocity root found")
    _, velocity_1, velocity_2 = min(physical)
    return velocity_1, velocity_2


def find_species_velocities(concentration, electron_temperature, ion_temperature,
                            light_species, heavy_species):
    """Return light and heavy ion presheath velocities in m/s."""
    if not 0.0 < concentration < 1.0:
        raise ValueError("Two-species ion concentration must be between 0 and 1")
    if light_species.atomic_mass > heavy_species.atomic_mass:
        raise ValueError("light_species must not be heavier than heavy_species")
    critical, sound_1, sound_2 = _critical_velocity(
        concentration, electron_temperature, ion_temperature,
        light_species, heavy_species,
    )
    if abs(sound_1 - sound_2) <= critical:
        return float(sound_1), float(sound_2)
    a = concentration * sound_1**2
    b = (1.0 - concentration) * sound_2**2
    candidates = np.roots([
        1.0,
        2.0 * critical,
        critical**2 - a - b,
        -2.0 * b * critical,
        -b * critical**2,
    ])
    return _physical_velocity_root(
        candidates, critical, sound_1, sound_2, concentration
    )


def presheath_state(propellant, discharge):
    """Return ion-density fractions, current-density fractions, and presheath velocities."""    
    ion_weights = {item.species.name: item.fraction * discharge.ionization_fraction(item.species.name) for item in propellant}
    total = sum(ion_weights.values())

    if total <= 0:
        raise ValueError("At least one species must have a positive ion fraction")
    ion_density_fractions = {name: value / total for name,value in ion_weights.items()}

    if len(propellant) == 1:
        species = propellant.species[0]
        velocity = _sound_speed(discharge.electron_temperature, species)
        return ion_density_fractions, {species.name: 1.0}, {species.name: float(velocity)}

    ordered = sorted(
        propellant,
        key=lambda item: (item.species.atomic_mass, item.species.charge),
    )

    light, heavy = ordered

    light_fraction = ion_density_fractions[light.species.name]

    light_velocity, heavy_velocity = find_species_velocities(
        light_fraction,
        discharge.electron_temperature,
        discharge.ion_temperature,
        light.species,
        heavy.species,
    )

    velocities = {
        light.species.name: light_velocity,
        heavy.species.name: heavy_velocity,
    }
    current_weights = {}
    for item in propellant:
        name = item.species.name
        charge = item.species.charge
        current_weights[name] = charge * ion_density_fractions[name]*velocities[name]

    total_current_weight = sum(current_weights.values())

    current_density_fractions = {name: w / total_current_weight for name, w in current_weights.items()}

    return ion_density_fractions, current_density_fractions, velocities
