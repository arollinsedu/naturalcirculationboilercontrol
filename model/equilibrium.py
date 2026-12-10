import numpy as np
from scipy.optimize import brentq

from model.thermodynamics import (
    thermodynamic_properties,
)

from model import parameters as par

from model.nonlinear import (
    stateRelations,
    rhs,
    output,
    dynamics
)

# Prescribed equilibrium conditions
V_wt0 = 57.1 # m^3
p0 = 8.5e6 # Pa
q_s0 = 49.9 # kg/s

# Equilibrium thermodynamic properties
rho_w0, rho_s0, h_w0, h_s0, T_s0 = (
    thermodynamic_properties(p0)
)

h_f0 = par.h_f
h_c0 = h_s0 - h_w0

# Equilibrium variables

#  mass conservation
q_f0 = q_s0

#  energy conservation
Q0 = q_s0 * (h_s0 - h_f0)

# Drum steam balance
V_sd0 = par.V_sd_0 + (
    par.T_d * q_f0 * (h_f0 - h_w0)
    / (rho_s0 * h_c0)
)

# Equilibrium input vector
U0 = np.array([Q0, q_f0, q_s0])


# Riser energy balance residual
def riser_residual(alpha_r):

    X = np.array([
        V_wt0,
        p0,
        alpha_r,
        V_sd0
    ])

    return rhs(X, U0)[2]


# Solve for equilibrium riser steam quality
alpha_r0 = brentq(
    riser_residual,
    1e-6,
    1.0,
    xtol=1e-12
)

# Equilibrium state vector
X0 = np.array([
    V_wt0,
    p0,
    alpha_r0,
    V_sd0
])

# Equilibrium output vector
Y0 = output(X0)

# Equilibrium verification
F0 = rhs(X0, U0)
X_dot0 = dynamics(X0, U0)

print("Equilibrium states:")
print(X0)

print("Equilibrium inputs:")
print(U0)

print("Equilibrium outputs:")
print(Y0)

print("Equilibrium residual:")
print(F0)

print("State derivatives:")
print(X_dot0)

# Normalized equilibrium residual
F_scale = np.array([q_s0, Q0, Q0, q_s0])

error = np.linalg.norm(F0 / F_scale, ord=np.inf)

# Mass matrix at equilibrium
M0 = stateRelations(X0)

# Nondimensionalized mass matrix
X_scale = np.abs(X0)

M0_scaled = (
    np.diag(1 / F_scale)
    @ M0
    @ np.diag(X_scale)
)

# Physical admissibility
V_wd0 = par.A_d * Y0[1] - V_sd0

print("\nNormalized residual:", error)
print("Mass matrix rank:", np.linalg.matrix_rank(M0_scaled))
print("Scaled condition number:", np.linalg.cond(M0_scaled))
print("Drum liquid volume:", V_wd0)

# Verification assertions
assert error < 1e-8
assert np.linalg.matrix_rank(M0_scaled) == 4
assert 0 < alpha_r0 < 1
assert 0 < V_wt0 < par.V_t
assert V_sd0 > 0
assert V_wd0 > 0
assert V_wd0 + V_sd0 < par.V_d
