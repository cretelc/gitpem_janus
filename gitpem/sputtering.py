"""Eckstein sputter yields, species/target fit registry, and volatile yields."""
from dataclasses import dataclass

import numpy as np
from scipy.constants import physical_constants

aB = physical_constants['Bohr radius'][0] * (1e10) # Angstrom


## Eckstein model [Eckstein & Preuss, 2003; Yim, 2017] ##
def nuclear_stopping_pwr(eps):
    ''' Nuclear stopping power based on the Krypton-Carbon potential '''
    return 0.5*np.log(1 + 1.2288*eps) / (eps + 0.1728*np.sqrt(eps) + 0.008*(eps**(0.1504)))

def Lindhard_screen_length(Zi, Zs):
    ''' Lindhard screen length [Eqn. 4, Eckstein & Preuss, 2003], Angstrom '''
    return aB * (9*(np.pi**2) / 128)**(1/3) * (Zi**(2/3) + Zs**(2/3))**(-0.5)

def reduced_energy(E, Mi, Ms, Zi, Zs):
    ''' Reduced energy for the nuclear stopping power. E in eV, masses in amu '''
    aL = Lindhard_screen_length(Zi, Zs)
    COULOMB_eV_ANG = 14.3996 # eV-Angstrom
    return E * (Ms / (Ms + Mi)) * (aL / (Zi*Zs*COULOMB_eV_ANG))

def Eckstein_yield_model(E, params):
    Q, lam, mu, Eth, sn, re = params
    X1 = np.maximum(E/Eth - 1.0, 0.0) ** mu
    w = re + 0.1728*re**(1/2) + 0.008*re**(0.1504) # Key to Yim's formulation
    return np.where(E > Eth, Q * sn * X1 / (lam/w + X1), 0.0)

def calculate_yield(E, Ztarget, Zincident, Mtarget, Mincident, params):
    Q, mu, lam, Eth = params
    re = reduced_energy(E, Mincident, Mtarget, Zincident, Ztarget)
    sn = nuclear_stopping_pwr(re)
    return Eckstein_yield_model(E, [Q, lam, mu, Eth, sn, re])


ATOMIC_NUMBERS = {"xe": 54, "i": 53, "kr": 36, "ar": 18, "o": 8, "h": 1, "n": 7,
                  "mo": 42, "c": 6, "ti": 22, "cu": 29,
                  "al2o3": 10, # per-atom average
                  "mo2n": (2 * 42 + 7) / 3, "moo3": (42 + 3 * 8) / 4,
                  "tin": (22 + 7) / 2, "tio2": (22 + 2 * 8) / 3}

ATOMIC_MASSES = {"xe": 131.29, "i": 126.90447, "kr": 83.80, "ar": 39.95, "o": 15.999,
                 "h": 1.008, "n": 14.007, "mo": 95.95, "c": 12.011, "ti": 47.867,
                 "cu": 63.546,
                 "al2o3": 101.960 / 5, # per-atom average
                 "mo2n": (2 * 95.95 + 14.007) / 3, "moo3": (95.95 + 3 * 15.999) / 4,
                 "tin": (47.867 + 14.007) / 2, "tio2": (47.867 + 2 * 15.999) / 3}


@dataclass
class EcksteinParameters:
    Q: float
    mu: float
    lambda_: float
    threshold_energy: float
    incident_ion: str
    target_atom: str

    def calculate_yield(self, energy):
        return calculate_yield(energy,
                               ATOMIC_NUMBERS[self.target_atom],
                               ATOMIC_NUMBERS[self.incident_ion],
                               ATOMIC_MASSES[self.target_atom],
                               ATOMIC_MASSES[self.incident_ion],
                               [self.Q, self.mu, self.lambda_, self.threshold_energy])


@dataclass(frozen=True)
class VolatileProduct:
    name: str
    incident_ions_per_molecule: float = 1.0
    target_atoms_per_molecule: float = 1.0


## Fit registry, (Q, mu, lambda, Eth [eV]) ##
FITS = {
    ("Xe", "mo"): (18.4, 2.2, 1.7, 14.2),
    ("Xe", "c"): (4.0, 1.8, 0.8, 21.0),
    ("Ar", "mo"): (6.3606, 1.9562, 0.1339, 28.2149),
    ("Ar", "c"): (2.4576, 1.3952, 1.2622, 68.8460),
    ("Kr", "mo"): (11.9419, 1.6911, 0.1412, 38.6337),
    ("Kr", "c"): (3.4372, 2.2366, 1.3628, 88.2918),
    # O+ on Mo: Hechtl and Bohdansky (1984), NIFS-DATA-23, Fig. 169
    ("O", "mo"): (2.223855, 0.401794, 0.025405, 134.700535),
    ("O", "ti"): (2.707897, 0.404559, 0.0121123, 39.988575),
    ("O", "c"): (1.0171, 2.0102, 9.6110, 34.1293),
    ("N", "mo"): (1.7000, 1.8032, 0.1157, 28.2561),
    ("N", "c"): (0.7481, 1.7701, 5.4288, 34.9372),
    ("H", "mo"): (0.0114, 1.1469, 0.5124, 201.4886),
    ("H", "c"): (0.0241, 1.4103, 1.3533, 38.6300),
    # Behrisch/Eckstein table; Xe uses the Yim (2017) row
    ("Xe", "ti"): (6.0, 3.0, 56.0, 7.0),
    ("Xe", "al2o3"): (0.3, 1.6, 2.8, 5.0),
    ("Xe", "cu"): (41.0, 3.1, 2.4, 12.0),
    ("Ar", "ti"): (4.8957, 1.8291, 0.3152, 25.019),
    ("Ar", "cu"): (14.8712, 2.3907, 1.9417, 12.9166),
    ("Kr", "ti"): (8.4878, 2.2691, 0.4445, 30.9784),
    ("Kr", "cu"): (16.6183, 2.3257, 0.3072, 21.3482),
    ("N", "ti"): (1.8168, 2.0297, 0.2321, 16.5403),
    ("N", "cu"): (3.4102, 2.1567, 0.1595, 15.6557),
    ("H", "ti"): (0.0207, 0.9427, 0.6214, 77.1765),
    ("H", "cu"): (0.0566, 1.9914, 0.5015, 61.7219),
    # Atomic iodine, fit to GPR sputter-yield curves
    ("I", "c"): (4.97554, 2.37299, 2.79145, 71.6249),
    ("I", "cu"): (59.5519, 2.97959, 8.41588, 8.09589),
    ("I", "mo"): (24.3919, 2.11432, 1.56397, 12.2199),
    ("I", "ti"): (8.21643, 2.09735, 0.905669, 15.0684),
}

# Molecular projectiles use the atomic fit with Y_molecule(E) = n * Y_atom(E/n),
# applied in erosion.py.
for _atom in ("O", "N", "H"):
    for _target in ("mo", "c"):
        FITS[(_atom + "2", _target)] = FITS[(_atom, _target)]

# Bayesian best-sample fits to the Table 5.10 TRIM Mode 3 campaign
COMPOUND_FITS = {
    ("H", "mo2n"): (0.12782201501999055, 0.10223827526707685, 2.3315133198733164, 113.07069595074857),
    ("H", "moo3"): (0.008730866260133145, 0.8246555931240244, 0.2147913337452596, 102.9303467378278),
    ("H", "tin"): (0.027250684897795627, 0.655024769407938, 0.24194707601631693, 102.29939396190241),
    ("H", "tio2"): (0.018020364079242183, 0.6408191244243344, 0.2796187940097698, 100.07135124051992),
    ("N", "mo2n"): (2.250473840261898, 1.7140814603981993, 0.0968796592808133, 27.99691663575093),
    ("N", "moo3"): (0.6440386244350674, 1.3741620444142335, 0.09277917692795405, 19.90828921931658),
    ("N", "tin"): (1.4268803819247955, 1.0101239306618728, 0.03597703005360117, 29.199859996399134),
    ("N", "tio2"): (0.8757996699952207, 0.6348461042069925, 0.03326733858953255, 28.505280207667617),
    # Archived values, not part of the Table 5.10 campaign
    ("O", "mo2n"): (2.748032, 0.683674, 0.014156, 49.587366),
    ("O", "moo3"): (0.7201962966612719, 1.8089043174343151, 0.07133540913043376, 26.97318442203601),
    ("O", "tin"): (1.601332, 0.313710, 0.014814, 44.810886),
    ("O", "tio2"): (0.9419914884461486, 0.6345897202267674, 0.031625498522690414, 29.844584283926682),
}

# Volatile (chemical) sputtering closures. H-C, O-C and N2-C were refit in log-y
# space over 10-1500 eV to total target-atom removal data.
VOLATILE_FITS = {
    ("O", "c"): {"CO2": {"product": VolatileProduct("CO2", incident_ions_per_molecule=2),
                         "model": "constant", "threshold_energy": 0.0,
                         "yield_multiplier": 1.0}},
    ("H", "c"): {"CH4": {"product": VolatileProduct("CH4", incident_ions_per_molecule=4,
                                                    target_atoms_per_molecule=1),
                         "model": "rise_peak_fall", "threshold_energy": 0.0,
                         "characteristic_energy": 46.1775376, "shape": 1.0,
                         "yield_multiplier": 0.0230402674}},
    # Not verified against data
    ("I", "ti"): {"TiI4": {"product": VolatileProduct("TiI4", incident_ions_per_molecule=4,
                                                      target_atoms_per_molecule=1),
                           "model": "constant", "threshold_energy": 0.0,
                           "characteristic_energy": 0.0, "yield_multiplier": 1e-5}},
    ("N", "c"): {"CN": {"product": VolatileProduct("CN", incident_ions_per_molecule=1,
                                                   target_atoms_per_molecule=1),
                        "model": "saturation", "threshold_energy": 14.9671478,
                        "characteristic_energy": 0.10839113,
                        "yield_multiplier": 0.571773431}},
    ("O2", "c"): {"CO2": {"product": VolatileProduct("CO2", incident_ions_per_molecule=1.0),
                          "model": "constant", "threshold_energy": 0.0,
                          "yield_multiplier": 1.0}},
    ("N2", "c"): {"CN": {"product": VolatileProduct("CN", incident_ions_per_molecule=0.5,
                                                    target_atoms_per_molecule=1.0),
                         "model": "saturation", "threshold_energy": 14.9671478,
                         "characteristic_energy": 0.10839113,
                         "yield_multiplier": 0.571773431}},
}

TARGET_SYMBOLS = {"mo": "mo", "molybdenum": "mo", "c": "c", "carbon": "c", "graphite": "c",
                  "ti": "ti", "titanium": "ti", "cu": "cu", "copper": "cu",
                  "al2o3": "al2o3", "alumina": "al2o3"}


## Functions ##
def target_symbol(material):
    ''' Material object or name -> registry key '''
    name = (material if isinstance(material, str) else material.name).strip().lower()
    return TARGET_SYMBOLS.get(name, name)

def species_symbol(species):
    name = species.strip() if isinstance(species, str) else species.name.strip()
    return name[:1].upper() + name[1:].lower()

def atomic_symbol(species):
    ''' Strip the atom count from a molecular species, e.g. N2 -> N '''
    name = species_symbol(species)
    return name.rstrip("0123456789") if species.atoms_per_particle > 1 else name

def make_eckstein_parameters(species, fit, target):
    Q, mu, lam, Eth = fit
    return EcksteinParameters(Q, mu, lam, Eth,
                              incident_ion=atomic_symbol(species).lower(),
                              target_atom=target_symbol(target))

def lookup_fit(registry, species, target):
    fit = registry.get((species_symbol(species), target))
    if fit is None and species.atoms_per_particle > 1:
        fit = registry.get((atomic_symbol(species), target))
    if fit is None:
        raise KeyError(f"No sputter fit for {species.name} on {target}")
    return fit

def sputter_parameters(species, material):
    target = target_symbol(material)
    return make_eckstein_parameters(species, lookup_fit(FITS, species, target), target)

def select_compound(propellant, material):
    ''' Compound formed on this grid material by this propellant, or "" '''
    return propellant.compound_options.get(material.name.strip().lower(), "").strip()

def select_volatile(propellant, species, material):
    ''' Volatile product fit for this species-target pair, or None '''
    pair = (species_symbol(species), target_symbol(material))
    product_name = ""
    for configured_pair, configured_product in propellant.volatile_options.items():
        incident, target = configured_pair.split("-", 1)
        if (species_symbol(incident), target_symbol(target)) == pair:
            product_name = str(configured_product).strip()
            break
    if not product_name:
        return None
    for registered_name, fit in VOLATILE_FITS.get(pair, {}).items():
        if registered_name.casefold() == product_name.casefold():
            return fit
    raise KeyError(f"No volatile fit for {pair[0]} on {pair[1]} producing {product_name}")

def volatile_sputter_yield(energy, stoichiometric_yield, physical_threshold,
                           characteristic_energy, threshold_multiplier=1.0, fit=None):
    yield_multiplier = 1.0
    if fit is not None:
        model                 = fit.get("model", "saturation")
        chemical_threshold    = fit.get("threshold_energy", threshold_multiplier * physical_threshold)
        characteristic_energy = fit.get("characteristic_energy", characteristic_energy)
        yield_multiplier      = fit.get("yield_multiplier", 1.0)
    else:
        chemical_threshold = threshold_multiplier * physical_threshold

    if energy <= chemical_threshold:
        return 0.0

    if fit is not None and model == "constant":
        shape_factor = 1.0
    elif fit is None or model == "saturation":
        shape_factor = 1.0 - np.exp(-(energy - chemical_threshold) / characteristic_energy)
    elif model == "rise_peak_fall":
        shape = fit["shape"]
        reduced = (energy - chemical_threshold) / characteristic_energy
        shape_factor = reduced ** shape * np.exp(shape * (1.0 - reduced))
    else:
        raise ValueError(f"Unsupported volatile yield model: {model}")
    return float(yield_multiplier * stoichiometric_yield * shape_factor)

def sputter_yield(Y_B, Y_BbAb, theta_compound):
    ''' Surface-weighted clean and compound yield '''
    return (1 - theta_compound) * Y_B + theta_compound * Y_BbAb

def make_yield_function(species, metallic_target, compound_target, theta_compound, clean_parameters):
    ''' Yield vs. energy with theta_compound as the surface compound fraction '''
    Y_B = clean_parameters.calculate_yield
    if not compound_target or theta_compound == 0.0:
        return lambda E: sputter_yield(Y_B(E), 0.0, 0.0)
    compound = target_symbol(compound_target)
    Y_BbAb = make_eckstein_parameters(species, lookup_fit(COMPOUND_FITS, species, compound),
                                      compound).calculate_yield
    return lambda E: sputter_yield(Y_B(E), Y_BbAb(E), theta_compound)
