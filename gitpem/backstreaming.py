"""Beamlet radius and electron backstreaming limit [Williams 2003]."""
import numpy as np
from numpy import sqrt, log
from scipy.constants import pi, epsilon_0 as eps0, elementary_charge as q
from scipy.constants import electron_mass as me, Avogadro as N_A


## Functions ##
def AMU2kg(Ma):
    return (1e-3) * Ma / N_A

def vth(Te, M=me):
    ''' Average electron thermal speed '''
    return (8*q*Te / (pi*M))**(1/2)

def j_CL(M, V, d):
    ''' Child-Langmuir current density. M in amu, V = Vd - Va, d = intergrid distance '''
    M_kg = AMU2kg(M)
    return (4 * eps0 / 9) * (2 * q / M_kg)**(0.5) * (V**(3/2) / (d**2))

def eff_grid_gap(lg, ts, ds):
    return ((lg + ts)**2 + (ds/2)**2)**(1/2)

def beam_area_model(j_bar=1, a=0.619, b=0.011, c=-0.045):
    ''' Returns (rb/ra)^2 '''
    return a*j_bar + (b/j_bar) + c

def retarding_Vsp(Vbp, Te, ebs_ratio, ion_mass, Vdp):
    ''' Equation 5, Williams 2003 '''
    M = AMU2kg(ion_mass)
    A = 2*ebs_ratio
    B = pi*(me/M)
    C = (Vdp-Vbp) / Te
    return Vbp + Te*log(A*sqrt(B*C))

def spacecharge_effect(Jb, Vdp, Vsp, ion_mass, db, da):
    ''' Equation 8 and A7, Williams 2003 '''
    M = AMU2kg(ion_mass)
    A = Jb / (2 * pi * eps0)
    B = (M/(2 * q *(Vdp - Vsp)))**(1/2)
    C = (1/2) - log(db/da)
    return A*B*C

def reduced_Vebs(plume_Te, ra, near_plume_electron_density, Vsp, plume_potential, Ilimit):
    ''' Vebs with exp(Phi) -> 0 '''
    cbar = vth(plume_Te)
    A = pi * ra**2
    random_current_density = q * near_plume_electron_density*cbar / (4)
    c1 = A*random_current_density
    c2 = np.exp((Vsp - plume_potential) / plume_Te)
    Phi = -c1 * c2 / Ilimit
    return Phi * plume_Te + Vsp


def average_accel_radius(thruster):
    w = thruster.settings.w
    return w * thruster.accel.upstream_radius + (1.0 - w) * thruster.accel.downstream_radius

def calculate_beamlet_radius(thruster, prepared):
    return float(average_accel_radius(thruster)
                 * np.sqrt(beam_area_model(j_bar=prepared["normalized_current_density"])))

def calculate_backstreaming_potential(thruster, prepared, beamlet_radius):
    throttle = thruster.throttle
    settings = thruster.settings
    ra       = average_accel_radius(thruster)

    retarding_potential = retarding_Vsp(throttle.plume.potential,
                                        throttle.plume.electron_temperature,
                                        settings.Rebs,
                                        thruster.propellant.atomic_mass,
                                        throttle.beam_voltage)
    thickness_factor = np.exp(-thruster.accel.thickness / (2.0 * ra))
    saddlepoint_potential = settings.alpha_ebs_sp * retarding_potential * thickness_factor

    space_charge = spacecharge_effect(prepared["beamlet_current"],
                                      throttle.beam_voltage,
                                      saddlepoint_potential,
                                      thruster.propellant.atomic_mass,
                                      2 * beamlet_radius * 1e-3,
                                      2 * ra * 1e-3)
    reduced_potential = reduced_Vebs(throttle.plume.electron_temperature,
                                     ra * 1e-3,
                                     throttle.plume.electron_density,
                                     saddlepoint_potential,
                                     throttle.plume.potential,
                                     prepared["beamlet_current"] * settings.Rebs)
    return float(-settings.alpha_ebs_dv * space_charge + reduced_potential)
