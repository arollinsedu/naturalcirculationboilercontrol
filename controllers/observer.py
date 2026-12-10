import numpy as np
import control as ct
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.integrate import trapezoid
from scipy.optimize import linear_sum_assignment

import analysis.open_loop as ol
import controllers.lqi as lqi

# Normalized plant matrices
A_bar = lqi.A_bar
B_bar = lqi.B_bar
C_bar = lqi.C_bar
D_bar = lqi.D_bar
E_bar = lqi.E_bar

# Augmented plant matrices
A_a = lqi.A_a
B_a = lqi.B_a
C_a = lqi.C_a
B_r = lqi.B_r
E_a = lqi.E_a

# Final LQI controller
Ka_final = lqi.Ka_final
Kx_final = lqi.Kx_final
Ki_final = lqi.Ki_final

A_lqi_final = lqi.A_lqi_final

# Simulation parameters
scenarios = lqi.scenarios
t = lqi.t
T = lqi.T
dt = lqi.dt

# Final LQI spectral abscissa
alpha_lqi_final = np.max(
    np.real(np.linalg.eigvals(A_lqi_final))
)

evaluateLQIResponse = lqi.responseEval
lqiPerformance = lqi.controllerPerformance

observerSpeedFactors = np.array([3, 5, 10])
poleDistribution = np.array([1.0, 1.5, 4.0, 6.0])

# Observer gain synthesis
def synthesizeObserver(gamma_o):

    observerPoles = (-gamma_o * abs(alpha_lqi_final) * poleDistribution)
    L = ct.place(A_bar.T, C_bar.T, observerPoles).T
    A_o = A_bar - L @ C_bar
    eigenvalues = np.linalg.eigvals(A_o)

    return L, A_o, observerPoles, eigenvalues

# Eigenvalue verification

def verifyEigenvalues(actual, expected):

    differences = np.abs(actual[:, None] - expected[None, :])

    rows, columns = linear_sum_assignment(differences)

    return np.allclose(actual[rows], expected[columns], rtol=1e-5, atol=1e-8)

# Initial observer investigation

observerGains = {}

for gamma_o in observerSpeedFactors:

    L, A_o, observerPoles, eigenvalues = (synthesizeObserver(gamma_o))
    alpha_o = np.max(np.real(eigenvalues))
    tau_o = 1 / abs(alpha_o)
    observerGains[gamma_o] = L

    print("\nObserver speed factor:", gamma_o)
    print("Desired observer poles:")
    print(observerPoles)
    print("Observer gain matrix:")
    print(L)
    print("Actual observer eigenvalues:")
    print(eigenvalues)
    print("Spectral abscissa:", alpha_o)
    print("Characteristic time:", tau_o)
    print("Observer gain norm:", np.linalg.norm(L, ord=2))
    print("Pole placement verified:", verifyEigenvalues(eigenvalues, observerPoles))
    print("Observer stable:", alpha_o < 0)

# Observer-based closed-loop system

def observerClosedLoop(L):

    A_o = A_bar - L @ C_bar

    observerCoupling = np.vstack([B_bar @ Kx_final, np.zeros((2, 4))])

    A_olqi = np.block([[A_lqi_final, observerCoupling], [np.zeros((4, 6)), A_o]])
    B_olqi = np.vstack([B_r, np.zeros((4, 2))])
    E_olqi = np.vstack([E_a.reshape(6, 1), E_bar.reshape(4, 1)])
    N_olqi = np.vstack([np.zeros((4, 2)), -np.identity(2), -L])
    C_olqi = np.hstack([C_a, np.zeros((2, 4))])

    return (A_olqi, B_olqi, E_olqi, N_olqi, C_olqi)

# Separation principle verification

def verifySeparationPrinciple(L):

    A_olqi,  B_olqi, E_olqi, N_olqi, C_olqi = observerClosedLoop(L)

    A_o = A_bar - L @ C_bar

    expectedEigenvalues = np.concatenate([np.linalg.eigvals(A_lqi_final), np.linalg.eigvals(A_o)])
    actualEigenvalues = np.linalg.eigvals(A_olqi)
    verified = verifyEigenvalues(actualEigenvalues, expectedEigenvalues)

    alpha_olqi = np.max(np.real(actualEigenvalues))

    print("Combined closed-loop eigenvalues:")
    print(actualEigenvalues)
    print("Separation principle verified:", verified)
    print("Combined spectral abscissa:", alpha_olqi)
    print("Combined system stable:", alpha_olqi < 0)

    return verified 

def simulateObserver(L, scenario, time=None, initialError=None, noise=None):

    if time is None:
        time = t

    if initialError is None:
        initialError = np.zeros(4)

    if noise is None:
        noise = np.zeros((2, len(time)))

    A_olqi, B_olqi, E_olqi, N_olqi, C_olqi = observerClosedLoop(L)

    B_sim = np.hstack([B_olqi, E_olqi, N_olqi])
    D_sim = np.zeros((2, 5))

    sys = ct.ss(A_olqi, B_sim, C_olqi, D_sim)

    xo0 = np.concatenate([np.zeros(6), initialError])

    w = np.vstack([np.tile(scenario.reshape(3, 1), (1, len(time))), noise])

    response = ct.forced_response(sys, T=time, U=w, X0=xo0, return_x=True)

    return response

def evaluateObserver(L, scenario, time=None, initialError=None, noise=None):

    response = simulateObserver(L, scenario, time, initialError, noise)

    x = response.states[:4, :]
    xi = response.states[4:6, :]
    x_tilde = response.states[6:10, :]

    x_hat = x - x_tilde

    y = response.outputs
    r = response.inputs[:2, :]

    e = r - y
    u = -Kx_final @ x_hat - Ki_final @ xi

    return e, u, y, x, x_hat, x_tilde

estimationTime = np.linspace(0, 300, 3001)
initialEstimationError = np.full(4, 0.01)

estimationResponses = {}


def verifyEstimation(L):

    e, u, y, x, x_hat, x_tilde = evaluateObserver(
        L, np.zeros(3), time=estimationTime, initialError=initialEstimationError
    )

    errorNorm = np.linalg.norm(x_tilde, axis=0)
    estimationCost = trapezoid(errorNorm**2, x=estimationTime)

    print("Initial estimation error norm:", errorNorm[0])
    print("Final estimation error norm:", errorNorm[-1])
    print("Maximum estimation error norm:", np.max(errorNorm))
    print("Integrated squared estimation error:", estimationCost)
    print("Maximum control perturbations (%):", 100 * np.max(np.abs(u), axis=1))

    return estimationCost, errorNorm

def observerPerformanceMetrics(L):

    ISE = 0.0
    ISCE = 0.0

    for scenario in scenarios:

        e, u, y, x, x_hat, x_tilde = evaluateObserver(L, scenario)

        ISE += trapezoid(np.sum(e**2, axis=0), x=t)
        ISCE += trapezoid(np.sum(u**2, axis=0), x=t)

    J = ISE + 0.04 * ISCE

    return ISE, ISCE, J

def evaluateDisturbanceEstimation(L):

    scenario = np.array([0, 0, 0.01])

    e, u, y, x, x_hat, x_tilde = evaluateObserver(L, scenario)

    A_o = A_bar - L @ C_bar

    theoreticalError = -np.linalg.solve(A_o, E_bar.reshape(4, 1) * scenario[2]).flatten()
    numericalError = x_tilde[:, -1]

    verified = np.allclose(theoreticalError, numericalError, rtol=1e-5, atol=1e-8)

    disturbanceErrorNorm = np.linalg.norm(numericalError)

    print("Theoretical steady-state estimation error:")
    print(theoreticalError)
    print("Numerical steady-state estimation error:")
    print(numericalError)
    print("Steady-state error verified:", verified)
    print("Final output tracking errors (%):", 100 * e[:, -1])
    print("Steady-state estimation error norm:", disturbanceErrorNorm)

    return disturbanceErrorNorm

noiseTime = np.linspace(0, 600, 3001)
noiseAmplitude = 1e-4

measurementNoise = noiseAmplitude * np.vstack([
    np.sin(2 * np.pi * 0.05 * noiseTime),
    np.sin(2 * np.pi * 0.08 * noiseTime)
])


def evaluateNoiseSensitivity(L):

    e, u, y, x, x_hat, x_tilde = evaluateObserver(
        L, np.zeros(3), time=noiseTime, noise=measurementNoise
    )

    rmsEstimationError = np.sqrt(np.mean(x_tilde**2))
    rmsControlEffort = np.sqrt(np.mean(u**2))
    rmsOutputDeviation = np.sqrt(np.mean(y**2))

    print("RMS estimation error:", rmsEstimationError)
    print("RMS control perturbation:", rmsControlEffort)
    print("RMS output deviation:", rmsOutputDeviation)

    return rmsEstimationError, rmsControlEffort, rmsOutputDeviation

observerResults = []

for gamma_o, L in observerGains.items():

    print("\n" + "=" * 60)
    print("Observer speed factor:", gamma_o)

    verifySeparationPrinciple(L)

    print("\nInitial estimation error verification:")

    estimationCost, errorNorm = verifyEstimation(L)
    estimationResponses[gamma_o] = errorNorm

    print("\nDisturbance-induced estimation error:")

    disturbanceError = evaluateDisturbanceEstimation(L)

    print("\nClosed-loop performance:")

    ISE, ISCE, J = observerPerformanceMetrics(L)

    print("ISE:", ISE)
    print("ISCE:", ISCE)
    print("Common performance index:", J)

    print("\nMeasurement noise sensitivity:")

    rmsEstimationError, rmsControlEffort, rmsOutputDeviation = evaluateNoiseSensitivity(L)

    observerResults.append([
        gamma_o,
        np.linalg.norm(L, ord=2),
        estimationCost,
        disturbanceError,
        ISE,
        ISCE,
        J,
        rmsEstimationError,
        rmsControlEffort,
        rmsOutputDeviation
    ])

observerResults = np.array(observerResults)

print("\nObserver performance comparison:")
print(observerResults)

# Final observer selection

gamma_o_final = 5
L_final = observerGains[gamma_o_final]

A_o_final = A_bar - L_final @ C_bar
A_olqi_final, B_olqi_final, E_olqi_final, N_olqi_final, C_olqi_final = observerClosedLoop(L_final)

print("\nFinal observer speed factor:", gamma_o_final)
print("Final observer gain matrix:")
print(L_final)
print("Final observer eigenvalues:")
print(np.linalg.eigvals(A_o_final))
print("Final observer-based closed-loop eigenvalues:")
print(np.linalg.eigvals(A_olqi_final))

def plotEstimationConvergence():

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "mathtext.fontset": "stix"
    })

    fig, ax = plt.subplots(figsize=(3.5, 3.0))

    for gamma_o, errorNorm in estimationResponses.items():

        ax.semilogy(
            estimationTime,
            np.maximum(errorNorm, 1e-16),
            linewidth=1.2,
            label=fr"$\gamma_o={gamma_o}$"
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Estimation error norm $\|\tilde{x}\|_2$")
    ax.set_xlim(0, 300)

    ax.grid(True, which="both", linewidth=0.5, alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, frameon=False)

    fig.tight_layout()

    saveDir = Path("figures")
    saveDir.mkdir(parents=True, exist_ok=True)

    fig.savefig(saveDir / "observer_error_convergence.pdf", bbox_inches="tight")
    fig.savefig(saveDir / "observer_error_convergence.png", dpi=600, bbox_inches="tight")


def plotObserverComparison():

    scenario = np.array([0, 0, 0.01])

    e_lqi, u_lqi, y_lqi = evaluateLQIResponse(Ka_final, scenario)
    e_obs, u_obs, y_obs, x, x_hat, x_tilde = evaluateObserver(L_final, scenario)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.5), sharex=True)

    variableNames = ["Pressure", "Water level", "Feedwater", "Steam flow"]

    idealResponses = [y_lqi[0], y_lqi[1], u_lqi[0], u_lqi[1]]
    observerResponses = [y_obs[0], y_obs[1], u_obs[0], u_obs[1]]

    for i, ax in enumerate(axes.flatten()):

        ax.plot(t, 100 * idealResponses[i], linestyle="--", linewidth=1.0, label="Full-state LQI")
        ax.plot(t, 100 * observerResponses[i], linestyle="-", linewidth=1.3, label="Observer-based LQI")

        ax.set_title(f"({chr(97+i)}) {variableNames[i]}")
        ax.set_ylabel("Perturbation (%)")
        ax.set_xlim(0, 600)

        ax.grid(True, linewidth=0.5, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False)

    fig.supxlabel("Time (s)", fontsize=10)

    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.12, top=0.85, hspace=0.35, wspace=0.35)

    saveDir = Path("figures")
    saveDir.mkdir(parents=True, exist_ok=True)

    fig.savefig(saveDir / "observer_lqi_comparison.pdf", bbox_inches="tight")
    fig.savefig(saveDir / "observer_lqi_comparison.png", dpi=600, bbox_inches="tight")


if __name__ == "__main__":
    plotObserverComparison()
    plotEstimationConvergence()
    plt.show(block=True)
