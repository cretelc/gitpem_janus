"""Classes that hold the thruster, its operating points, and the facility.
Classes store the physical things; the physics lives in the other modules."""
from dataclasses import dataclass, field


@dataclass
class Material:
    name: str
    atomic_mass: float   # amu
    atomic_number: float
    density: float      # g/mm3


## Material library ##
MOLYBDENUM = Material("Molybdenum", 95.95, 42, 0.01022)
GRAPHITE   = Material("Graphite", 12.011, 6, 0.00225)
TITANIUM   = Material("Titanium", 47.867, 22, 0.004506)
COPPER     = Material("Copper", 63.546, 29, 0.00896)
# Eckstein needs one target mass and atomic number, so Al2O3 uses per-atom averages.
ALUMINA    = Material("Alumina", 101.960 / 5, 10, 0.00395)

MATERIALS = {m.name.lower(): m for m in (MOLYBDENUM, GRAPHITE, TITANIUM, COPPER, ALUMINA)}


def material_by_name(name):
    try:
        return MATERIALS[name.strip().lower()]
    except KeyError:
        raise KeyError(f"Unknown material {name!r}; available: {sorted(MATERIALS)}") from None


## Grids ##
@dataclass
class Screen:
    radius: float            # mm
    thickness: float         # mm
    material: Material
    ion_transparency: float  # fraction of presheath ions passing the screen
    theta_compound: float    # compound fraction of the grid surface


@dataclass
class Accel:
    downstream_radius: float # mm
    upstream_radius: float   # mm
    thickness: float         # mm
    material: Material
    sputter_split: list      # [downstream, upstream] barrel recession split, [eta_b1, 1 - eta_b1]
    theta_compound: float


@dataclass
class Optics:
    accel_grid: Accel
    screen_grid: Screen
    grid_gap: float          # mm
    aperture_spacing: float  # mm
    major_radius: float      # m
    number_of_apertures: int


## Operating point ##
@dataclass
class Plume:
    potential: float            # V
    electron_temperature: float # eV
    electron_density: float     # m-3
    divergence_angle: float     # deg
    near_plume_length: float    # mm


@dataclass
class Discharge:
    potential: float            # V
    ion_density: float          # m-3
    neutral_density: float      # m-3
    electron_temperature: float # eV
    ion_temperature: float      # eV
    ionization_fractions: dict  # species name -> ionized fraction

    def ionization_fraction(self, species_name):
        return self.ionization_fractions[species_name]


@dataclass
class Settings:
    ''' Model closures and calibration factors for one throttle level. '''
    Rebs: float                      # electron backstreaming ratio limit
    w: float                         # upstream-radius weight in the average accel radius
    cex_collision_energy: float | None  # eV; None uses 0.75*(Vb - Va)
    chem_Ec: float                   # eV, volatile yield characteristic energy
    neutral_gas_temperature: float   # K
    neutral_clausing_factor: float
    sputter_yield_multiplier: float
    alpha_cex_ig: float
    alpha_cex_np: float
    kappa_cex_ig: float | None       # None routes near-plume CEX by projected area
    kappa_cex_np: float
    alpha_ebs_sp: float
    alpha_ebs_dv: float
    alpha_I_beam: float
    alpha_chem_th: float
    alpha_sym_single: float
    alpha_asym_single: float
    alpha_sym_double: float
    alpha_asym_double: float


@dataclass
class Throttle:
    name: str
    beam_current: float      # A
    beamlet_current: float   # A
    beam_voltage: float      # V
    accel_voltage: float     # V
    double_single_ratio: float
    plume: Plume
    discharge: Discharge
    settings: Settings


@dataclass
class Thruster:
    name: str
    optics: Optics
    propellant: object
    throttle: Throttle = None

    @property
    def accel(self):
        return self.optics.accel_grid

    @property
    def screen(self):
        return self.optics.screen_grid

    @property
    def settings(self):
        return self.throttle.settings

    def set_throttle(self, throttle):
        self.throttle = throttle


## Facility ##
@dataclass
class BeamTarget:
    material: Material
    deposit_material_yield: float  # yield for sputtering deposited target material off the grid
    kinetic_target_atom_rate: float = 0.0
    volatile_target_atom_rate: float = 0.0
    total_target_atom_loss_rate: float = 0.0
    kinetic_target_atom_backflux: float = 0.0
    volatile_generation_rates: dict = field(default_factory=dict)
    cumulative_volatile_particles: dict = field(default_factory=dict)

    def record(self, kinetic_rate, volatile_rate, backflux, volatile_rates, dt_seconds):
        self.kinetic_target_atom_rate     = float(kinetic_rate)
        self.volatile_target_atom_rate    = float(volatile_rate)
        self.total_target_atom_loss_rate  = float(kinetic_rate + volatile_rate)
        self.kinetic_target_atom_backflux = float(backflux)
        self.volatile_generation_rates    = dict(volatile_rates)
        for product, rate in volatile_rates.items():
            self.cumulative_volatile_particles[product] = (
                self.cumulative_volatile_particles.get(product, 0.0) + rate * dt_seconds)


@dataclass
class Environment:
    name: str
    neutral_density: float   # m-3
    wall_distance: float     # m, inf for space
    beam_target: BeamTarget
