
# Analytical linearization of the Astrom-Bell drum-boiler model

import numpy as np

from model import parameters as par

from model.thermodynamics import (
    thermodynamic_properties,
    thermodynamic_derivatives
)

from model.nonlinear import stateRelations


def jacobians(X, U):

    # state vector
    V_wt, p, alpha_r, V_sd = X

    #  input vector
    Q, q_f, q_s = U

    # Thermodynamic properties
    rho_w, rho_s, h_w, h_s, t_s = (
        thermodynamic_properties(p)
    )

    # Thermodynamic pressure derivatives
    drho_w_dp, drho_s_dp, dh_w_dp, dh_s_dp, dt_s_dp = (
        thermodynamic_derivatives(p)
    )

    # Feedwater enthalpy
    h_f = par.h_f

    # Latent heat of vaporization
    h_c = h_s - h_w

    # Latent heat pressure derivative
    dh_c_dp = dh_s_dp - dh_w_dp

    # Auxiliary variable
    eta = alpha_r * (rho_w - rho_s) / rho_s

    # Average riser void fraction
    alpha_v_bar = (
        rho_w / (rho_w - rho_s)
        * (1 - np.log1p(eta) / eta)
    )

    # Void fraction partial derivative with respect to pressure
    dalpha_v_bar_dp = (
        1 / (rho_w - rho_s)**2
        * (rho_w * drho_s_dp - rho_s * drho_w_dp)
        * (
            1
            + rho_w / (rho_s * (1 + eta))
            - (rho_s + rho_w) / (eta * rho_s)
            * np.log1p(eta)
        )
    )

    # Void fraction partial derivative with respect to steam quality
    dalpha_v_bar_dalpha_r = (
        rho_w / (rho_s * eta)
        * (
            np.log1p(eta) / eta
            - 1 / (1 + eta)
        )
    )

    # Downcomer flow constant
    K = 2 * par.A_dc * par.g * par.V_r / par.k

    # Downcomer mass flow rate
    q_dc = np.sqrt(
        K * rho_w * (rho_w - rho_s) * alpha_v_bar
    )

    # Downcomer flow derivative with respect to pressure
    dq_dc_dp = (
        K / (2 * q_dc)
        * (
            (2 * rho_w - rho_s)
            * alpha_v_bar * drho_w_dp

            - rho_w * alpha_v_bar * drho_s_dp

            + rho_w * (rho_w - rho_s)
            * dalpha_v_bar_dp
        )
    )

    # Downcomer flow derivative with respect to steam quality
    dq_dc_dalpha_r = (
        K * rho_w * (rho_w - rho_s)
        / (2 * q_dc)
        * dalpha_v_bar_dalpha_r
    )

    # STATE JACOBIAN F_X

    # Partial derivative of F2 with respect to pressure
    dF2_dp = -q_s * dh_s_dp

    # Partial derivative of F3 with respect to pressure
    dF3_dp = -alpha_r * (
        q_dc * dh_c_dp
        + h_c * dq_dc_dp
    )

    # Partial derivative of F3 with respect to steam quality
    dF3_dalpha_r = -h_c * (
        q_dc + alpha_r * dq_dc_dalpha_r
    )

    # Partial derivative of F4 with respect to pressure
    dF4_dp = (
        (par.V_sd_0 - V_sd) / par.T_d
        * drho_s_dp

        - q_f / h_c**2
        * (
            h_c * dh_w_dp
            + (h_f - h_w) * dh_c_dp
        )
    )

    # Partial derivative of F4 with respect to drum steam volume
    dF4_dV_sd = -rho_s / par.T_d

    # Assemble state Jacobian
    F_X = np.array([
        [0, 0,       0,             0],
        [0, dF2_dp,  0,             0],
        [0, dF3_dp,  dF3_dalpha_r,  0],
        [0, dF4_dp,  0,             dF4_dV_sd]
    ])

    # INPUT JACOBIAN F_U

    F_U = np.array([
        [0, 1,                 -1],
        [1, h_f,               -h_s],
        [1, 0,                  0],
        [0, (h_f - h_w) / h_c,  0]
    ])

    # OUTPUT JACOBIAN C

    C = np.array([
        [0, 1, 0, 0],

        [
            1 / par.A_d,

            par.V_r / par.A_d
            * dalpha_v_bar_dp,

            par.V_r / par.A_d
            * dalpha_v_bar_dalpha_r,

            1 / par.A_d
        ]
    ])

    # DIRECT FEEDTHROUGH MATRIX D

    D_all = np.zeros((2, 3))


    return F_X, F_U, C, D_all


def linearize(X0, U0):

    # Evaluate coefficient matrix at equilibrium
    M0 = stateRelations(X0)

    # Evaluate Jacobians at equilibrium
    F_X, F_U, C, D_all = jacobians(X0, U0)

    # Construct state-space matrices
    A = np.linalg.solve(M0, F_X)

    B_all = np.linalg.solve(M0, F_U)

    return A, B_all, C, D_all

def mimo_system(X0, U0):

    # Evaluate verified linearized system
    A, B_all, C, D_all = linearize(X0, U0)

    # Manipulated inputs: feedwater and steam mass flow
    B = B_all[:, 1:3]

    # External disturbance: heat input
    E = B_all[:, 0:1]

    # Direct control feedthrough
    D = D_all[:, 1:3]

    # Direct disturbance feedthrough
    D_d = D_all[:, 0:1]

    return A, B, C, D, E, D_d