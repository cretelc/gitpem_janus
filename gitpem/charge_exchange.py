"""Resonant and non-resonant charge-exchange cross sections."""

import numpy as np
from scipy.constants import elementary_charge


## Constants and Conversions
EV_TO_AU = 1.0 / 27.2114
VELOCITY_SI_TO_AU = 1.0 / 2.1877e6
BOHR_AREA_M2 = 2.8003e-21


class ChargeExchange:
    """Shared composition weighting for electron-transfer calculations."""

    def __init__(self, model_settings):
        self.model_settings = model_settings

    def _energy_for(self, energy_ev, species):
        if isinstance(energy_ev, dict):
            return energy_ev[species.name]
        return energy_ev

    def effective_cross_sections(self, propellant, energy_ev):
        cross_sections = {}
        for projectile_item in propellant:
            projectile = projectile_item.species
            projectile_energy = self._energy_for(energy_ev, projectile)
            effective_cross_section = 0.0

            for target_item in propellant:
                target = target_item.species
                if projectile.name == target.name:
                    cross_section = self.symmetric_cross_section(
                        projectile_energy, projectile
                    )
                else:
                    cross_section = self.asymmetric_cross_section(
                        projectile_energy, projectile, target
                    )
                effective_cross_section += target_item.fraction * cross_section

            cross_sections[projectile.name] = effective_cross_section

        return cross_sections


## Sakabe 1992, Arbitrary, non-transition-elements cross section
def sakabe_cross_section(energy_ev, species):
    M_amu = species.atomic_mass
    v_cm_s = 1.38914e6 * np.sqrt(energy_ev / M_amu)
    A = 1.81e-14
    B = 2.12e-15
    I0 = 13.6 # eV
    I = species.first_ionization_energy
    return (A - B*np.log10(v_cm_s) * (I/I0)**-1.5) *(1e-4) # -> m^2


## Asymmetric Double charge transfer
A = {1: [1.43e-12, 0.76e-12],
     2: [1.08e-12, 0.95e-12],
     3: [5.50e-14, 5.8e-14],
     4: [3.57e16, 8.9e-16]}

alpha = {1: [1.17, 0.09],
         2: [0.71, 0.14],
         3: [2.10, 0.24],
         4: [4.20, 0.79]}

beta = {1: [-2.76, 0.19],
        2: [-2.80, 0.32],
        3: [-2.89, 0.39],
        4: [-3.03, 0.86]}

def muller_salzborn_cross_section(projectile_charge_state: int, 
                                  electrons_transferred:int,
                                  species):
    ''' Muller-Salzborn model, techincally valid for all combinations but with large errors'''
    i = projectile_charge_state
    k = electrons_transferred
    I = species.first_ionization_energy

    return A[k][0] * (i**alpha[k][0]) * (I**beta[k][0]) * (1e-4) # -> m^2


## Symmetric Single and Double charge transfer
def miller_cross_section(energy_ev, 
                         species,
                         electrons_transferred: int = 1):
    """Return a species' resonant Miller cross section in square meters."""
    if energy_ev <= 0:
        raise ValueError("CEX collision energy must be positive")

    if electrons_transferred == 1:
        A = species.cex_parameter_a
        B = species.cex_parameter_b

        if A is None or B is None:
            raise ValueError(
                f"{species.name} has no single-electron Miller parameters"
            )

    elif electrons_transferred == 2:
        A = species.double_cex_parameter_a
        B = species.double_cex_parameter_b

        if A is None or B is None:
            raise ValueError(
                f"{species.name} has no double-electron Miller parameters"
            )

    else:
        raise ValueError(
            "Miller CEX supports one or two transferred electrons"
        )
    
    angstrom_squared = A - B * np.log10(energy_ev)

    return max(0.0, float(angstrom_squared)) * 1e-20 # -> m^2


def collision_velocity(energy_ev, projectile):
    """Convert projectile energy in eV to relative velocity in m/s."""
    if energy_ev <= 0:
        raise ValueError("CEX collision energy must be positive")
    return float(np.sqrt(
        2.0 * energy_ev * elementary_charge / projectile.particle_mass
    ))


class FriedmanDucharmeCEX:
    """Friedman–DuCharme non-resonant single-electron capture model.

    Energies supplied to the constructor are in eV. ``calculate_cross_section``
    accepts relative velocity in m/s and returns square metres.
    """

    def __init__(
        self,
        target_binding_energy,
        projectile_binding_energy,
        projectile_charge_state,
        target_atomic_number,
        projectile_atomic_number,
    ):

        if target_binding_energy <= 0 or projectile_binding_energy <= 0:
            raise ValueError("Binding energies must be positive")
        
        self.energy_defect = abs( target_binding_energy - projectile_binding_energy ) * EV_TO_AU
        if self.energy_defect == 0:
            raise ValueError("Friedman–DuCharme requires a non-resonant reaction")

        if not 1 <= projectile_charge_state < 8:
            raise ValueError("Friedman–DuCharme requires 1 <= charge state < 8")

        self.target_binding_energy = target_binding_energy * EV_TO_AU
        self.projectile_binding_energy = projectile_binding_energy * EV_TO_AU
        self.projectile_charge = projectile_charge_state
        self.target_atomic_number = target_atomic_number
        self.projectile_atomic_number = projectile_atomic_number

    def calculate_cross_section(self, velocity_si):
        if velocity_si <= 0:
            raise ValueError("Collision velocity must be positive")

        peak_velocity = self._peak_velocity()
        scaled_peak_velocity = self._scaled_peak_velocity(peak_velocity)

        predicted_scaled_peak = 6.13 * np.exp(-2.33 * scaled_peak_velocity)
        peak_cross_section = predicted_scaled_peak * self.projectile_charge**0.64 * self.target_binding_energy**-1.94

        scaled_velocity = velocity_si * VELOCITY_SI_TO_AU / peak_velocity

        shape = 1.89 * scaled_peak_velocity**0.57

        asymmetry = (
            0.33
            * self.target_binding_energy**1.09
            * scaled_peak_velocity**0.44
            * self.target_atomic_number**0.23
            * self.projectile_atomic_number**0.33
        )

        scaled_cross_section = np.exp(
            -(abs(scaled_velocity - 1.0) ** shape)
            / scaled_velocity**asymmetry
        )
        return float(scaled_cross_section * peak_cross_section * BOHR_AREA_M2)

    def _peak_velocity(self):
        denominator = np.sqrt(self.projectile_charge) * ( np.sqrt(self.target_binding_energy) + np.sqrt(self.projectile_binding_energy) )
        ratio = self.energy_defect / denominator
        if self.projectile_charge <= 2:
            return 1.26 * np.sqrt(ratio)

        elif self.projectile_charge > 2:
            return 3.25 * ratio

    def _scaled_peak_velocity(self, peak_velocity):
        return (
            peak_velocity
            * self.projectile_charge**-0.89
            * self.target_binding_energy**-0.23
        )


def friedman_ducharme_cross_section(
    energy_ev, projectile, target, projectile_charge_state=1
):
    """Return a directional Friedman-DuCharme CEX cross section."""
    if projectile_charge_state == 1:
        projectile_energy = projectile.first_ionization_energy

    elif projectile_charge_state == 2:
        projectile_energy = projectile.second_ionization_energy
        if projectile_energy is None:
            raise ValueError(
                f"{projectile.name} has no second ionization energy"
            )
    else:
        raise ValueError("Only singly and doubly charged CEX are supported")

    target_energy = target.first_ionization_energy

    model = FriedmanDucharmeCEX(
        target_binding_energy=target_energy,
        projectile_binding_energy=projectile_energy,
        projectile_charge_state=projectile_charge_state,
        target_atomic_number=target.atomic_number,
        projectile_atomic_number=projectile.atomic_number,
    )
    return model.calculate_cross_section(
        collision_velocity(energy_ev, projectile)
    )


class SingleElectronTransfer(ChargeExchange):
    """Single-electron transfer using each projectile species' model choices."""

    def symmetric_cross_section(self, energy_ev, species):
        model = species.single_symmetric_cex_model
        if model == "miller":
            raw_cross_section = miller_cross_section(
                energy_ev, species, electrons_transferred=1
            )
        elif model == "sakabe_izawa":
            raw_cross_section = sakabe_cross_section(energy_ev, species)
        else:
            raise ValueError(f"Unsupported single symmetric CEX model: {model}")
        return self.model_settings.alpha_sym_single * raw_cross_section

    def asymmetric_cross_section(self, energy_ev, projectile, target):
        model = projectile.single_asymmetric_cex_model
        if model == "friedman_ducharme":
            raw_cross_section = friedman_ducharme_cross_section(
                energy_ev,
                projectile,
                target,
                projectile_charge_state=1,
            )
        else:
            raise ValueError(f"Unsupported single asymmetric CEX model: {model}")
        return self.model_settings.alpha_asym_single * raw_cross_section


class DoubleElectronTransfer(ChargeExchange):
    """Double-electron transfer using each projectile species' model choices."""

    def symmetric_cross_section(self, energy_ev, species):
        if not species.supports_double_charge:
            return 0.0
        model = species.double_symmetric_cex_model
        if model == "miller":
            raw_cross_section = miller_cross_section(
                energy_ev, species, electrons_transferred=2
            )
        elif model == "muller_salzborn":
            raw_cross_section = muller_salzborn_cross_section(
                projectile_charge_state=2,
                electrons_transferred=2,
                species=species,
            )
        else:
            raise ValueError(f"Unsupported double symmetric CEX model: {model}")
        return self.model_settings.alpha_sym_double * raw_cross_section

    def asymmetric_cross_section(self, energy_ev, projectile, target):
        if not projectile.supports_double_charge:
            return 0.0
        if target.second_ionization_energy is None:
            return 0.0

        energy_defect = (
            projectile.first_ionization_energy
            + projectile.second_ionization_energy
            - target.first_ionization_energy
            - target.second_ionization_energy
        )
        if energy_defect < 0:
            return 0.0

        model = projectile.double_asymmetric_cex_model
        if model == "muller_salzborn":
            raw_cross_section = muller_salzborn_cross_section(
                projectile_charge_state=2,
                electrons_transferred=2,
                species=target,
            )
        else:
            raise ValueError(f"Unsupported double asymmetric CEX model: {model}")
        return self.model_settings.alpha_asym_double * raw_cross_section


def effective_cross_sections(propellant, energy_ev, model_settings):
    return SingleElectronTransfer(model_settings).effective_cross_sections(
        propellant, energy_ev
    )


def effective_double_cross_sections(propellant, energy_ev, model_settings):
    return DoubleElectronTransfer(model_settings).effective_cross_sections(
        propellant, energy_ev
    )
