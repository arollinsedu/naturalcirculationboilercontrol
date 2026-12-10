import numpy as np
import control as ct
import analysis.open_loop as ol
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.integrate import trapezoid
from scipy.optimize import minimize


A_bar = ol.A_bar
B_bar = ol.B_bar
C_bar = ol.C_bar
D_bar = ol.D_bar
E_bar = ol.E_bar


def piClosedLoop(Kpp, Kip, Kpl, Kil):

    Kp = np.array([[0, Kpl], [Kpp, 0]])
    Ki = np.array([[0, Kil], [Kip, 0]])

    A_pi = np.block([[A_bar - B_bar @ Kp @ C_bar, B_bar @ Ki], [-C_bar, np.zeros((2,2))]])
    B_pi = np.vstack([B_bar @ Kp, np.identity(2)])
    C_pi = np.hstack([C_bar, np.zeros((2, 2))])
    E_pi = np.vstack([E_bar, np.zeros((2, 1))])
    return A_pi, B_pi, C_pi, E_pi


def spectralAnalysis(Kpp, Kip, Kpl, Kil):

    A_pi, B_pi, C_pi, E_pi = piClosedLoop(Kpp, Kip, Kpl, Kil)

    eigenvalues = np.linalg.eigvals(A_pi)

    return np.max(np.real(eigenvalues))

#gain tuning --> will use numerical optimization
inputTolerances = np.array([0.01, 0.02, 0.03, 0.05, 0.075, 0.10])
outputTolerance = 0.01

Qe = np.identity(2) # assigns Qe to identity, which weights the tracking errors equally

for x in inputTolerances:

    rho = (outputTolerance / x) ** 2
    R = rho * np.identity(2)

    print('input tolerance: ', x)
    print('Control effort weight: ', rho)


# Initial stabilizing gain 

KppValues = np.array([-0.1, -0.5, -1, -2, -5, -10])
KplValues = np.array([0.1, 0.5, 1, 2, 5])
TiValues = np.array([100, 300, 1000])

stableGains = []

for Kpp in KppValues:
    for Kpl in KplValues:
        for Ti in TiValues:

            Kip = Kpp / Ti
            Kil = Kpl / Ti

            alpha = spectralAnalysis(
                Kpp, Kip, Kpl, Kil
            )

            if alpha < 0:

                stableGains.append([
                    Kpp, Kip, Kpl, Kil, alpha
                ])

stableGains = np.array(stableGains)

print("Stable gain combinations:")
print(stableGains)

print("Number of stable combinations:",
      len(stableGains))

A_pi, B_pi, C_pi, E_pi = piClosedLoop(-5, -0.005, 1, 0.001)

assert A_pi.shape == (6, 6)
assert B_pi.shape == (6, 2)
assert C_pi.shape == (2, 6)
assert E_pi.shape == (6, 1)

bestIndex = np.argmin(stableGains[:, 4])

theta0 = stableGains[bestIndex, :4]
alpha0 = stableGains[bestIndex, 4]

print(" Initial gains:", theta0)
print("Spectral abscissa:", alpha0)

A_pi, B_pi, C_pi, E_pi = piClosedLoop(*theta0)

print("Closed-loop eigenvalues:")
print(np.linalg.eigvals(A_pi))

scenarios = np.array([
    [0.01, 0, 0],
    [0, 0.01, 0],
    [0, 0, 0.01]
])

xa0 = np.zeros(6)

#time simulation vector
tau = 1 / abs(alpha0)

T = 6000
dt = 1

t = np.arange(0, T + dt, dt)

def simulatePI(theta, scenario):

    A_pi, B_pi, C_pi, E_pi = piClosedLoop(*theta)

    B_sim = np.hstack([B_pi, E_pi])
    D_sim = np.zeros((2, 3))

    sys = ct.ss(A_pi, B_sim, C_pi, D_sim)

    w = np.tile(scenario.reshape(3, 1), (1, len(t)))

    #simulation that takes the system, sum time vector, external input time histories, inital augmented state vector, and returns a response including the state time histories
    response = ct.forced_response(sys, T=t, U=w, X0=xa0, return_x=True)

    return response

def evaluateResponse(theta, scenario):

    response = simulatePI(theta, scenario)

    y = response.outputs
    r = response.inputs[:2, :]
    e = r - y

    xi = response.states[4:6, :]

    Kpp, Kip, Kpl, Kil = theta

    Kp = np.array([[0, Kpl], [Kpp, 0]])
    Ki = np.array([[0, Kil], [Kip, 0]])

    u = Kp @ e + Ki @ xi

    return e, u, y

for scenario in scenarios:

    e, u, y = evaluateResponse(theta0, scenario)

    print("\nScenario:", scenario)

    print("Final outputs:")
    print(y[:, -1])

    print("Final tracking errors:")
    print(e[:, -1])

    print("Maximum absolute tracking errors:")
    print(np.max(np.abs(e), axis=1))

    print("Maximum absolute control inputs:")
    print(np.max(np.abs(u), axis=1))

def controllerPerformance(theta, Qe, R):

    # Evaluate closed-loop stability before simulation
    alpha = spectralAnalysis(*theta)

    # Assign numerical penalty to unstable candidates
    if alpha >= 0:
        return 1e6 + 1e6 * alpha

    J_total = 0.0

    try:

        with np.errstate(over="raise", invalid="raise"):

            for scenario in scenarios:

                e, u, y = evaluateResponse(theta, scenario)

                # Check for numerically invalid responses
                if not np.all(np.isfinite(e)):
                    return 1e6

                if not np.all(np.isfinite(u)):
                    return 1e6

                trackingCost = np.sum(e * (Qe @ e), axis=0)
                controlCost = np.sum(u * (R @ u), axis=0)

                L = trackingCost + controlCost

                J = trapezoid(L, x=t)

                J_total += J

    except FloatingPointError:

        print("Numerically invalid gains:", theta)
        print("Spectral abscissa:", alpha)

        return 1e6

    if not np.isfinite(J_total):
        return 1e6

    return J_total

epsilon = 1e-4

def stabilityConstraint(theta):

    alpha = spectralAnalysis(*theta)

    return -alpha - epsilon

#sequential least squares programming
#verifies that theta equals the gains to minimize the performance equation

def optimizePI(theta0, Qe, R):

    constraint = {
        "type": "ineq",
        "fun": stabilityConstraint
    }

    result = minimize(controllerPerformance, theta0, args=(Qe, R), method="SLSQP", constraints=[constraint], options={ "maxiter": 200,"ftol": 1e-9})
    return result

# ## optimizationResults = []

# for tolerance in inputTolerances:

#     rho = (outputTolerance / tolerance) ** 2
#     R = rho * np.identity(2)

#     J0 = controllerPerformance(theta0, Qe, R)

#     result = optimizePI(theta0, Qe, R)

#     theta_opt = result.x
#     J_opt = result.fun
#     alpha_opt = spectralAnalysis(*theta_opt)

#     J_verified = controllerPerformance(theta_opt, Qe, R)

#     costVerified = (
#         np.isfinite(J_verified)
#         and J_verified < 1e6
#         and np.isclose(J_opt, J_verified, rtol=1e-8, atol=1e-10)
#     )

#     print("Verified performance index:", J_verified)
#     print("Performance index verified:", costVerified)

#     improvement = (J0 - J_opt) / J0 * 100
#     print("Performance index reduction (%):", improvement)

#     print("\nInput tolerance:", tolerance)
#     print("Control effort weight:", rho)
#     print("Optimization successful:", result.success)
#     print("Optimization message:", result.message)
#     print("Optimized gains:", theta_opt)
#     print("Initial performance index:", J0)
#     print("Final performance index:", J_opt)
#     print("Spectral abscissa:", alpha_opt)

#     if result.success and alpha_opt <= -epsilon and costVerified:
#         optimizationResults.append([
#             tolerance,
#             rho,
#             *theta_opt,
#             J0,
#             J_opt,
#             alpha_opt
#         ])

# optimizationResults = np.array(optimizationResults) 
# ##

optimizationResults = np.load("pi_optimization_results.npy")

def performanceMetrics(theta):

    ISE = 0.0
    ISCE = 0.0

    for scenario in scenarios:

        e, u, y = evaluateResponse(theta, scenario)

        ISE += trapezoid(
            np.sum(e**2, axis=0), x=t
        )

        ISCE += trapezoid(
            np.sum(u**2, axis=0), x=t
        )

    return ISE, ISCE

performanceResults = []

ISE0, ISCE0 = performanceMetrics(theta0)

print("\nInitial controller performance")
print("ISE:", ISE0)
print("ISCE:", ISCE0)

for row in optimizationResults:

    tolerance = row[0]
    rho = row[1]
    theta_opt = row[2:6]
    J_opt = row[7]

    ISE, ISCE = performanceMetrics(theta_opt)

    J_reconstructed = ISE + rho * ISCE

    performanceResults.append([
        tolerance,
        rho,
        ISE,
        ISCE
    ])

    print("\nInput tolerance:", tolerance)
    print("ISE:", ISE)
    print("ISCE:", ISCE)
    print("Reconstructed performance index:", J_reconstructed)
    print("Reconstruction verified:",
          np.isclose(J_reconstructed, J_opt,
                     rtol=1e-8, atol=1e-10))

performanceResults = np.array(performanceResults)

def plotPerformanceTradeoff():

    fig, ax = plt.subplots(figsize=(3.5, 3.0))

    ax.plot(
        performanceResults[:, 3],
        performanceResults[:, 2],
        "o-",
        linewidth=1.2,
        markersize=4,
        label="Optimized PI"
    )

    for row in performanceResults:

        tolerance = row[0]
        ISE = row[2]
        ISCE = row[3]

        ax.annotate(
            f"{tolerance * 100:g}%",
            (ISCE, ISE),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_xlabel("Integrated squared control effort")
    ax.set_ylabel("Integrated squared error")

    ax.grid(True, linewidth=0.5, alpha=0.25)

    fig.tight_layout()

    save_dir = Path("figures")
    save_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        save_dir / "pi_performance_tradeoff.pdf",
        bbox_inches="tight"
    )

    plt.show()


# Final PI controller selection

selectedTolerance = 0.05

selectedIndex = np.argmin(
    np.abs(optimizationResults[:, 0] - selectedTolerance)
)

theta_final = optimizationResults[selectedIndex, 2:6]

A_pi, B_pi, C_pi, E_pi = piClosedLoop(*theta_final)

print("\nSelected PI controller gains:")
print(theta_final)

print("\nClosed-loop eigenvalues:")
print(np.linalg.eigvals(A_pi))

alpha_final = spectralAnalysis(*theta_final)

print("Spectral abscissa:", alpha_final)
print("Characteristic time:", 1 / abs(alpha_final))


# Final controller performance evaluation
np.save("pi_optimization_results.npy", optimizationResults)

for scenario in scenarios:

    e, u, y = evaluateResponse(theta_final, scenario)

    print("\nScenario:", scenario)

    print("Final outputs (%):")
    print(100 * y[:, -1])

    print("Final tracking errors (%):")
    print(100 * e[:, -1])

    print("Maximum absolute tracking errors (%):")
    print(100 * np.max(np.abs(e), axis=1))

    print("Maximum absolute control inputs (%):")
    print(100 * np.max(np.abs(u), axis=1))


def plotFinalResponse():

    scenarioNames = [
        "Pressure Tracking",
        "Water-Level Tracking",
        "Heat Disturbance Rejection"
    ]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7,
        "mathtext.fontset": "stix"
    })

    fig, axes = plt.subplots(
        3, 2,
        figsize=(7.16, 6.5),
        sharex=True
    )

    for i, scenario in enumerate(scenarios):

        e0, u0, y0 = evaluateResponse(theta0, scenario)
        ef, uf, yf = evaluateResponse(theta_final, scenario)

        colors = ["tab:blue", "tab:orange"]

        outputNames = ["Pressure", "Water level"]
        inputNames = ["Feedwater", "Steam flow"]

        for j in range(2):

            # Initial controller outputs
            axes[i, 0].plot(
                t, 100 * y0[j, :],
                color=colors[j],
                linestyle="--",
                linewidth=0.9,
                label=f"{outputNames[j]} (Initial)"
            )

            # Optimized controller outputs
            axes[i, 0].plot(
                t, 100 * yf[j, :],
                color=colors[j],
                linewidth=1.3,
                label=f"{outputNames[j]} (Optimized)"
            )

            # Reference
            axes[i, 0].axhline(
                100 * scenario[j],
                color=colors[j],
                linestyle=":",
                linewidth=0.8,
                alpha=0.5
            )

            # Initial controller inputs
            axes[i, 1].plot(
                t, 100 * u0[j, :],
                color=colors[j],
                linestyle="--",
                linewidth=0.9,
                label=f"{inputNames[j]} (Initial)"
            )

            # Optimized controller inputs
            axes[i, 1].plot(
                t, 100 * uf[j, :],
                color=colors[j],
                linewidth=1.3,
                label=f"{inputNames[j]} (Optimized)"
            )

        axes[i, 0].set_title(
            f"({chr(97 + 2*i)}) {scenarioNames[i]}"
        )

        axes[i, 1].set_title(
            f"({chr(98 + 2*i)}) {scenarioNames[i]}"
        )

        axes[i, 0].set_ylabel("Output perturbation (%)")
        axes[i, 1].set_ylabel("Input perturbation (%)")

        for ax in axes[i, :]:

            ax.set_xlim(0, 6000)
            ax.set_xticks(np.arange(0, 6001, 1000))

            ax.grid(True, linewidth=0.5, alpha=0.25)

            ax.legend(loc="best", frameon=True)

    fig.text(
        0.30, 0.97,
        "Regulated Outputs",
        ha="center",
        fontsize=11,
        fontweight="bold"
    )

    fig.text(
        0.77, 0.97,
        "Manipulated Inputs",
        ha="center",
        fontsize=11,
        fontweight="bold"
    )

    fig.supxlabel("Time (s)", fontsize=10)

    fig.subplots_adjust(
        left=0.105,
        right=0.98,
        bottom=0.09,
        top=0.90,
        hspace=0.32,
        wspace=0.34
    )

    save_dir = Path("figures")
    save_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        save_dir / "pi_control_optimized_comparison.pdf",
        format="pdf",
        bbox_inches="tight"
    )
    

    plt.show()

def plotFinalResponse():

    scenarioNames = [
        "Pressure Reference Tracking",
        "Water-Level Reference Tracking",
        "Heat Disturbance Rejection"
    ]

    outputNames = ["Pressure", "Water level"]
    inputNames = ["Feedwater", "Steam flow"]
    colors = ["tab:blue", "tab:orange"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "mathtext.fontset": "stix"
    })

    fig, axes = plt.subplots(
        3, 2,
        figsize=(7.16, 6.5),
        sharex=True
    )

    for i, scenario in enumerate(scenarios):

        e0, u0, y0 = evaluateResponse(theta0, scenario)
        ef, uf, yf = evaluateResponse(theta_final, scenario)

        for j in range(2):

            # Initial controller outputs
            axes[i, 0].plot(
                t, 100 * y0[j, :],
                color=colors[j],
                linestyle="--",
                linewidth=0.9,
                alpha=0.7,
                label=f"{outputNames[j]} (Initial)"
            )

            # Optimized controller outputs
            axes[i, 0].plot(
                t, 100 * yf[j, :],
                color=colors[j],
                linestyle="-",
                linewidth=1.3,
                label=f"{outputNames[j]} (Optimized)"
            )

            # Output reference
            axes[i, 0].axhline(
                100 * scenario[j],
                color=colors[j],
                linestyle=":",
                linewidth=0.8,
                alpha=0.5
            )

            # Initial controller inputs
            axes[i, 1].plot(
                t, 100 * u0[j, :],
                color=colors[j],
                linestyle="--",
                linewidth=0.9,
                alpha=0.7,
                label=f"{inputNames[j]} (Initial)"
            )

            # Optimized controller inputs
            axes[i, 1].plot(
                t, 100 * uf[j, :],
                color=colors[j],
                linestyle="-",
                linewidth=1.3,
                label=f"{inputNames[j]} (Optimized)"
            )

        # Subplot titles
        axes[i, 0].set_title(
            f"({chr(97 + 2*i)}) {scenarioNames[i]}",
            pad=6
        )

        axes[i, 1].set_title(
            f"({chr(98 + 2*i)}) {scenarioNames[i]}",
            pad=6
        )

        # Axis labels
        axes[i, 0].set_ylabel("Output perturbation (%)")
        axes[i, 1].set_ylabel("Input perturbation (%)")

        # Axis formatting
        for ax in axes[i, :]:

            ax.set_xlim(0, 3000)
            ax.set_xticks(np.arange(0, 3001, 500))

            ax.grid(
                True,
                linewidth=0.5,
                alpha=0.25
            )

            ax.legend(
                loc="best",
                frameon=True,
                framealpha=1.0,
                edgecolor="lightgray"
            )

    # Column titles
    fig.text(
        0.30, 0.97,
        "Regulated Outputs",
        ha="center",
        fontsize=11,
        fontweight="bold"
    )

    fig.text(
        0.77, 0.97,
        "Manipulated Inputs",
        ha="center",
        fontsize=11,
        fontweight="bold"
    )

    fig.supxlabel("Time (s)", fontsize=10, y=0.025)

    fig.subplots_adjust(
        left=0.105,
        right=0.98,
        bottom=0.09,
        top=0.90,
        hspace=0.32,
        wspace=0.34
    )

    # Save figure
    save_dir = Path("figures")
    save_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        save_dir / "pi_control_optimized_comparison.pdf",
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.04
    )

    fig.savefig(
        save_dir / "pi_control_optimized_comparison.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04
    )

    plt.show()   

if __name__ == "__main__":
    plotFinalResponse()