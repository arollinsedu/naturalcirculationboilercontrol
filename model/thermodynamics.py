# Thermodynamic property functions
# Conventional drum-boiler benchmark from Astrom and Bell

import numpy as np
from iapws import IAPWS97


def thermodynamic_properties(p):
   # Convert pressure from Pa to MPa
    P = p / 1e6

    # Saturated liquid and vapor states
    water = IAPWS97(P=P, x=0)
    steam = IAPWS97(P=P, x=1)

    # Thermodynamic properties
    rho_w = water.rho # kg/m^3
    rho_s = steam.rho # kg/m^3

    h_w = water.h * 1000 # J/kg
    h_s = steam.h * 1000 # J/kg

    t_s = steam.T # K


    return np.array([rho_w, rho_s, h_w, h_s, t_s])


def thermodynamic_derivatives(p, dp=100):

    lower_p = thermodynamic_properties(p - dp)
    upper_p = thermodynamic_properties(p + dp)

    phi_prime = (upper_p - lower_p) * (1/(2 * (dp)))

    return phi_prime
