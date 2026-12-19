"""Ion species library and one- or two-species propellant mixtures."""
from dataclasses import dataclass
from math import isclose

AMU_TO_KG = 1.66053906660e-27


@dataclass(frozen=True)
class Species:
    name: str
    atomic_mass: float                     # amu
    atomic_number: int
    first_ionization_energy: float         # eV
    second_ionization_energy: float | None # eV, None if no 2+ population
    cex_parameter_a: float | None = None   # Miller A, single transfer
    cex_parameter_b: float | None = None   # Miller B, single transfer
    double_cex_parameter_a: float | None = None
    double_cex_parameter_b: float | None = None
    single_symmetric_cex_model: str = "miller"            # or "sakabe_izawa"
    single_asymmetric_cex_model: str = "friedman_ducharme"
    double_symmetric_cex_model: str = "muller_salzborn"   # or "miller"
    double_asymmetric_cex_model: str = "muller_salzborn"
    atoms_per_particle: int = 1
    charge: int = 1

    @property
    def particle_mass(self):
        return self.atomic_mass * AMU_TO_KG

    @property
    def supports_double_charge(self):
        return self.second_ionization_energy is not None


@dataclass(frozen=True)
class SpeciesFraction:
    species: Species
    fraction: float


class Propellant:
    ''' One or two species. The two-species limit comes from the binary
        Baalrud presheath closure in presheath.py. '''
    def __init__(self, name, composition, compound_options=None, volatile_options=None):
        self.name             = name
        self.composition      = tuple(composition)
        self.compound_options = dict(compound_options or {})
        self.volatile_options = dict(volatile_options or {})
        if not 1 <= len(self.composition) <= 2:
            raise ValueError("Propellants must contain one or two species")
        total = sum(item.fraction for item in self.composition)
        if not isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Species fractions must sum to 1; got {total}")

    def __iter__(self):
        return iter(self.composition)

    def __len__(self):
        return len(self.composition)

    @property
    def species(self):
        return [item.species for item in self.composition]

    @property
    def atomic_mass(self):
        return sum(item.fraction * item.species.atomic_mass for item in self.composition)

    @property
    def particle_mass(self):
        return self.atomic_mass * AMU_TO_KG


def diatomic_species(atomic_species, cex_parameter_a, cex_parameter_b,
                     first_ionization_energy, second_ionization_energy):
    return Species(name=f"{atomic_species.name}2",
                   atomic_mass=2 * atomic_species.atomic_mass,
                   atomic_number=atomic_species.atomic_number,
                   cex_parameter_a=cex_parameter_a,
                   cex_parameter_b=cex_parameter_b,
                   first_ionization_energy=first_ionization_energy,
                   second_ionization_energy=second_ionization_energy,
                   atoms_per_particle=2,
                   charge=atomic_species.charge)


## Species library ##
# Ionization energies are NIST values.
XENON = Species("Xe", 131.293, 54, 12.12984, 20.9750,
                cex_parameter_a=87.3, cex_parameter_b=13.6,
                double_cex_parameter_a=45.7, double_cex_parameter_b=8.9,
                double_symmetric_cex_model="miller")
ARGON = Species("Ar", 39.95, 18, 15.759610, 27.62966,
                cex_parameter_a=87.3, cex_parameter_b=13.6)
# Miller A, B from Hause et al., 2015
KRYPTON = Species("Kr", 83.798, 36, 13.99961, 24.35984,
                  cex_parameter_a=80.7, cex_parameter_b=14.7,
                  double_cex_parameter_a=44.6, double_cex_parameter_b=9.8,
                  double_symmetric_cex_model="miller")
IODINE = Species("I", 126.90447, 53, 10.45126, 19.1313,
                 cex_parameter_a=108.46718, cex_parameter_b=15.73480)
OXYGEN = Species("O", 15.999, 8, 13.61805, 35.1211,
                 cex_parameter_a=30.91, cex_parameter_b=4.63)
NITROGEN = Species("N", 14.007, 7, 14.5341, 29.6013,
                   cex_parameter_a=30.26, cex_parameter_b=4.45)
HYDROGEN = Species("H", 1.009, 1, 13.598433, None,
                   cex_parameter_a=46.44, cex_parameter_b=9.37)
# Molecular second ionization energies are not yet selected, so no double CEX.
DIATOMIC_H = diatomic_species(HYDROGEN, 12.82, 2.15, 15.42593, None)
DIATOMIC_N = diatomic_species(NITROGEN, 53.48, 8.62, 15.581, None)
DIATOMIC_O = diatomic_species(OXYGEN, 28.40, 4.92, 12.0697, None)

SPECIES = {s.name.lower(): s for s in (XENON, ARGON, KRYPTON, IODINE, OXYGEN,
                                       NITROGEN, HYDROGEN, DIATOMIC_H,
                                       DIATOMIC_N, DIATOMIC_O)}


def species_by_name(name):
    try:
        return SPECIES[name.strip().lower()]
    except KeyError:
        raise KeyError(f"Unknown species {name!r}; available: {sorted(SPECIES)}") from None
