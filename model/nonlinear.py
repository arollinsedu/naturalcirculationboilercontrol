# Nonlinear mathematical model from Astrom and Bell

import numpy as np

from model import parameters as par

from model.thermodynamics import (
    thermodynamic_properties,
    thermodynamic_derivatives
)


def stateRelations(X):

    # Unpack state vector
    V_wt, p, alpha_r, V_sd = X

    # Thermodynamic properties
    rho_w, rho_s, h_w, h_s, t_s = thermodynamic_properties(p)

    # Thermodynamic pressure derivatives
    drho_w_dp, drho_s_dp, dh_w_dp, dh_s_dp, dt_s_dp = (
        thermodynamic_derivatives(p)
    )

    # Total steam volume
    V_st = par.V_t - V_wt

    # Latent heat of vaporization
    h_c = h_s - h_w

        # Auxiliary variable
    eta = alpha_r * (rho_w - rho_s) / rho_s

    # Average riser void fraction
    alpha_v_bar = (
        rho_w / (rho_w - rho_s)
        * (1 - np.log(1 + eta) / eta)
    )

    # Drum water volume
    V_wd = V_wt - par.V_dc - (1 - alpha_v_bar) * par.V_r

    # Void fraction partial derivative with respect to pressure
    dalpha_v_bar_dp = (
        1 / (rho_w - rho_s)**2
        * (rho_w * drho_s_dp - rho_s * drho_w_dp)
        * (
            1
            + rho_w / (rho_s * (1 + eta))
            - (rho_s + rho_w) / (eta * rho_s) * np.log(1 + eta)
        )
    )

    # Void fraction partial derivative with respect to steam quality
    dalpha_v_bar_dalpha_r = (
        rho_w / (rho_s * eta)
        * (np.log(1 + eta) / eta - 1 / (1 + eta))
    )

    # Global mass balance coefficients
    e11 = rho_w - rho_s

    e12 = V_wt * drho_w_dp + V_st * drho_s_dp

    # Global energy balance coefficients
    e21 = rho_w * h_w - rho_s * h_s

    e22 = (
        V_wt * (h_w * drho_w_dp + rho_w * dh_w_dp)
        + V_st * (h_s * drho_s_dp + rho_s * dh_s_dp)
        - par.V_t
        + par.m_t * par.C_p * dt_s_dp
    )

    # Riser dynamics coefficients
    e32 = (
        (rho_w * dh_w_dp - alpha_r * h_c * drho_w_dp)
        * (1 - alpha_v_bar) * par.V_r

        + ((1 - alpha_r) * h_c * drho_s_dp + rho_s * dh_s_dp)
        * alpha_v_bar * par.V_r

        + (rho_s + (rho_w - rho_s) * alpha_r)
        * h_c * par.V_r * dalpha_v_bar_dp

        - par.V_r
        + par.m_r * par.C_p * dt_s_dp
    )
    e33 = (
        ((1 - alpha_r) * rho_s + alpha_r * rho_w)
        * h_c * par.V_r * dalpha_v_bar_dalpha_r
    )

    # Drum dynamics coefficients
    e42 = e42 = (
        V_sd * drho_s_dp

        + (1 / h_c) * (
            rho_s * V_sd * dh_s_dp
            + rho_w * V_wd * dh_w_dp
            - V_sd
            - V_wd
            + par.m_d * par.C_p * dt_s_dp
        )

        + alpha_r * (1 + par.beta) * par.V_r * (
            alpha_v_bar * drho_s_dp
            + (1 - alpha_v_bar) * drho_w_dp
            + (rho_s - rho_w) * dalpha_v_bar_dp
        )
    )
    e43 = e43 = (
        alpha_r * (1 + par.beta)
        * (rho_s - rho_w)
        * par.V_r * dalpha_v_bar_dalpha_r
    )
    e44 = rho_s

    # Coefficient matrix
    M = np.array([
        [e11, e12,   0,   0],
        [e21, e22,   0,   0],
        [  0, e32, e33,   0],
        [  0, e42, e43, e44]
    ])

    return M

def rhs(X, U):

    # Unpack state vector
    V_wt, p, alpha_r, V_sd = X

    # Unpack input vector
    Q, q_f, q_s = U

    # Thermodynamic properties
    rho_w, rho_s, h_w, h_s, t_s = thermodynamic_properties(p)

    # Latent heat of vaporization
    h_c = h_s - h_w

    # Auxiliary variable
    eta = alpha_r * (rho_w - rho_s) / rho_s

    # Average riser void fraction
    alpha_v_bar = (
        rho_w / (rho_w - rho_s)
        * (1 - np.log(1 + eta) / eta)
    )

    # Downcomer mass flow rate
    q_dc = np.sqrt(
        (2 * rho_w * par.A_dc * par.g * par.V_r / par.k)
        * (rho_w - rho_s) * alpha_v_bar
    )

    # RHS components
    F_1 = q_f - q_s

    F_2 = Q + q_f * par.h_f - q_s * h_s

    F_3 = Q - alpha_r * h_c * q_dc

    F_4 = (
        (rho_s / par.T_d) * (par.V_sd_0 - V_sd)
        + (1 / h_c) * (par.h_f - h_w) * q_f
    )

    # RHS vector
    F = np.array([F_1, F_2, F_3, F_4])

    return F

def output(X):

    # Unpack state vector
    V_wt, p, alpha_r, V_sd = X

    # Thermodynamic properties
    rho_w, rho_s, h_w, h_s, t_s = thermodynamic_properties(p)

    # Auxiliary variable
    eta = alpha_r * (rho_w - rho_s) / rho_s

    # Average riser void fraction
    alpha_v_bar = (
        rho_w / (rho_w - rho_s)
        * (1 - np.log1p(eta) / eta)
    )

    # Drum water volume
    V_wd = V_wt - par.V_dc - (1 - alpha_v_bar) * par.V_r

    # Output components
    g_1 = p
    g_2 = (V_wd + V_sd) / par.A_d

    # Output vector
    Y = np.array([g_1, g_2])

    return Y

def dynamics(X, U):

    # Evaluate coefficient matrix
    M = stateRelations(X)

    # Evaluate RHS vector
    F = rhs(X, U)

    # Solve for state derivatives
    X_dot = np.linalg.solve(M, F)

    return X_dot