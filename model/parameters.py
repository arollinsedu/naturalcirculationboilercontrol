# Physical model parameters for the Astrom-Bell drum-boiler model
# All dimensional quantities are expressed in SI units.

from iapws import IAPWS97

# REFERENCES
#
# [1] K. J. Astrom and R. D. Bell,
#     "Drum-boiler dynamics,"
#     Automatica, vol. 36, no. 3, pp. 363-378, 2000.
#     DOI: 10.1016/S0005-1098(99)00171-5
#
# [2] H. E. Emara-Shabaik, M. A. Habib, and I. Al-Zaharna,
#     "Prediction of risers' tubes temperature in water tube boilers,"
#     Applied Mathematical Modelling, vol. 33, no. 3,
#     pp. 1323-1336, 2009.
#     DOI: 10.1016/j.apm.2008.01.015
#
# [3] S. S. Bhase, M. Bhushan, S. Kadu, and S. Mukhopadhyay,
#     "Modified Extended Kalman Filtering for Nonlinear
#     Stochastic Differential Algebraic Systems,"
#     IFAC-PapersOnLine, vol. 53, no. 2, pp. 2341-2346, 2020.
#     DOI: 10.1016/j.ifacol.2020.12.2704


# GEOMETRIC PARAMETERS
# Source: [1], Section 5.1; [3], Table 2, p. 2345

V_d = 40 # Drum volume [m^3]
V_r = 37 # Riser volume [m^3]
V_dc = 11       # Downcomer volume [m^3]
A_d = 20        # Drum surface area [m^2]

# Downcomer cross-sectional area
# Source: [3], Table 2, p. 2345
A_dc = 0.38     # [m^2]


# METAL MASS PARAMETERS
# Source: [1], Section 5.1; [3], Table 2, p. 2345

m_t = 300000    # Total metal mass [kg]
m_r = 160000    # Riser metal mass [kg]

# Drum metal mass adopted from [3], Table 2, p. 2345.
# Reference [2] reports 140000 kg for the combined
# drum and downcomers, not the drum alone.
m_d = 10000     # Drum metal mass [kg]


# EMPIRICAL MODEL PARAMETERS
# Source: [1], Section 5.1; [3], Table 2, p. 2345

k = 25          # Dimensionless friction coefficient
beta = 0.3      # Empirical steam distribution coefficient
T_d = 12        # Steam residence time [s]


# THERMAL PARAMETERS
# Sources: [2], Table 2, p. 1330
#          [3], Table 2, p. 2345

C_p = 500       # Metal specific heat [J/(kg*K)]
V_sd_0 = 7.793  # Reference steam volume [m^3]


# FEEDWATER THERMODYNAMIC CONDITIONS
# Source: [2], Table 2, p. 1330

T_f = 238.6 + 273.15  # Feedwater temperature [K]

# Modeling assumption:
# Feedwater pressure is approximated by the reported
# nominal drum pressure in [2], Table 2.
p_f = 8.5e6          # Feedwater pressure [Pa]

# Feedwater specific enthalpy calculated using IAPWS-IF97.
# Convert pressure from Pa to MPa and enthalpy from
# kJ/kg to J/kg.
h_f = IAPWS97(P=p_f / 1e6, T=T_f).h * 1000


# DERIVED PARAMETERS

V_t = V_d + V_r + V_dc  # Total system volume [m^3]


# PHYSICAL CONSTANTS

g = 9.81        # Gravitational acceleration [m/s^2]