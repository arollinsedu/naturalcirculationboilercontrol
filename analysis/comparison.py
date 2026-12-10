import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.integrate import trapezoid
from matplotlib.lines import Line2D

import controllers.pi as pi
import controllers.observer as obs

# Existing controllers and common simulation conditions
A_bar = obs.A_bar
B_bar = obs.B_bar
C_bar = obs.C_bar
D_bar = obs.D_bar

theta_final = pi.theta_final
L_final = obs.L_final
scenarios = obs.scenarios
t = obs.t

assert np.array_equal(pi.t, t), "PI and observer-LQI time vectors must agree."
assert np.allclose(D_bar, 0), "Sensitivity derivation assumes zero plant feedthrough."

scenarioNames = ["Pressure tracking", "Water-level tracking", "Heat disturbance"]
controllerNames = ["PI", "Observer-LQI"]
saveDir = Path("figures")


def compareResponses():

    responses = {}
    totals = np.zeros((2, 2))

    for i, scenario in enumerate(scenarios):

        e_pi, u_pi, y_pi = pi.evaluateResponse(theta_final, scenario)
        e_obs, u_obs, y_obs, x, x_hat, x_tilde = obs.evaluateObserver(L_final, scenario)

        responses[i] = [(e_pi, u_pi, y_pi), (e_obs, u_obs, y_obs)]

        print("\nScenario:", scenarioNames[i])

        for j, (e, u, y) in enumerate(responses[i]):

            ISE = trapezoid(np.sum(e**2, axis=0), x=t)
            ISCE = trapezoid(np.sum(u**2, axis=0), x=t)
            totals[j] += [ISE, ISCE]

            # Both outputs must remain within 2% of the 1% test step.
            band = 0.02 * np.max(np.abs(scenario))
            outside = np.flatnonzero(np.any(np.abs(e) > band, axis=0))

            if len(outside) == 0:
                settlingTime = t[0]
            elif outside[-1] == len(t) - 1:
                settlingTime = np.nan
            else:
                settlingTime = t[outside[-1] + 1]

            print("\nController:", controllerNames[j])
            print("ISE:", ISE)
            print("ISCE:", ISCE)
            print("Common performance index:", ISE + 0.04 * ISCE)
            print("Peak absolute tracking errors (% nominal):", 100 * np.max(np.abs(e), axis=1))
            print("Peak absolute control perturbations (% nominal):", 100 * np.max(np.abs(u), axis=1))
            print("Final tracking errors (% nominal):", 100 * e[:, -1])
            print("Joint settling time (s):", settlingTime)

            if i < 2:
                reference = scenario[i]
                overshoot = 100 * max(0, np.max(y[i]) - reference) / reference
                print("Commanded-output overshoot (% of step):", overshoot)

    print("\nAggregate nominal performance:")
    print("Controller, ISE, ISCE, Jc")

    for j, (ISE, ISCE) in enumerate(totals):
        print(controllerNames[j], ISE, ISCE, ISE + 0.04 * ISCE)

    return responses


def plotComparison(responses):

    fig, axes = plt.subplots(3, 2, figsize=(7.16, 6.5), sharex=True)
    colors = ["tab:blue", "tab:orange"]
    styles = ["--", "-"]

    for i, scenario in enumerate(scenarios):

        for j, (e, u, y) in enumerate(responses[i]):

            for k in range(2):
                axes[i, 0].plot(t, 100 * y[k], color=colors[k], linestyle=styles[j], linewidth=1.1)
                axes[i, 1].plot(t, 100 * u[k], color=colors[k], linestyle=styles[j], linewidth=1.1)

        for k in range(2):
            axes[i, 0].axhline(100 * scenario[k], color=colors[k], linestyle=":", linewidth=0.7, alpha=0.5)

        axes[i, 0].set_title(f"({chr(97 + 2*i)}) {scenarioNames[i]}")
        axes[i, 1].set_title(f"({chr(98 + 2*i)}) {scenarioNames[i]}")
        axes[i, 0].set_ylabel("Output perturbation (%)")
        axes[i, 1].set_ylabel("Input perturbation (%)")

        for ax in axes[i]:
            ax.set_xlim(0, 3000)
            ax.grid(True, linewidth=0.5, alpha=0.25)

    handles = [
        Line2D([0], [0], color="black", linestyle="--", label="PI"),
        Line2D([0], [0], color="black", linestyle="-", label="Observer-LQI"),
        Line2D([0], [0], color=colors[0], label="Pressure / Feedwater"),
        Line2D([0], [0], color=colors[1], label="Water level / Steam flow")
    ]

    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=2, frameon=False)
    fig.supxlabel("Time (s)", fontsize=10, y=0.025)
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.09, top=0.86, hspace=0.35, wspace=0.35)

    fig.savefig(saveDir / "pi_lqi_comparison.pdf", bbox_inches="tight")
    fig.savefig(saveDir / "pi_lqi_comparison.png", dpi=600, bbox_inches="tight")


# Output sensitivity from the closed-loop measurement-noise channel.
# True output response to additive measurement noise is -T(s).
# Measured output response to the same noise is S(s) = I - T(s).

def sensitivityModels():

    Kpp, Kip, Kpl, Kil = theta_final

    Kp = np.array([[0, Kpl], [Kpp, 0]])
    Ki = np.array([[0, Kil], [Kip, 0]])

    A_pi = np.block([
        [A_bar - B_bar @ Kp @ C_bar, B_bar @ Ki],
        [-C_bar, np.zeros((2, 2))]
    ])

    N_pi = np.vstack([-B_bar @ Kp, -np.identity(2)])
    C_pi = np.hstack([C_bar, np.zeros((2, 2))])

    A_olqi, B_olqi, E_olqi, N_olqi, C_olqi = obs.observerClosedLoop(L_final)

    models = {
        "PI": (A_pi, N_pi, C_pi),
        "Observer-LQI": (A_olqi, N_olqi, C_olqi)
    }

    return models

def sensitivityAnalysis():

    omega = np.logspace(-6, 2, 3000)

    models = sensitivityModels()
    sensitivityResults = {}

    for controllerName, (A_cl, N_cl, C_cl) in models.items():

        sigmaS = np.zeros(len(omega))
        sigmaT = np.zeros(len(omega))

        I_cl = np.identity(A_cl.shape[0])
        I_y = np.identity(2)

        eigenvalues = np.linalg.eigvals(A_cl)
        alpha = np.max(np.real(eigenvalues))

        assert alpha < 0, "Closed-loop system is unstable."

        for i, w in enumerate(omega):

            Hn = C_cl @ np.linalg.solve(1j * w * I_cl - A_cl, N_cl)

            S = I_y + Hn
            Tcomp = -Hn

            sigmaS[i] = np.linalg.svd(S, compute_uv=False)[0]
            sigmaT[i] = np.linalg.svd(Tcomp, compute_uv=False)[0]

        indexS = np.argmax(sigmaS)
        indexT = np.argmax(sigmaT)

        Ms = sigmaS[indexS]
        Mt = sigmaT[indexT]

        sensitivityResults[controllerName] = {
            "sigmaS": sigmaS,
            "sigmaT": sigmaT,
            "Ms": Ms,
            "Mt": Mt,
            "omegaS": omega[indexS],
            "omegaT": omega[indexT]
        }

        print("\nController:", controllerName)
        print("Spectral abscissa:", alpha)
        print("Peak sensitivity:", Ms)
        print("Peak sensitivity (dB):", 20 * np.log10(Ms))
        print("Peak sensitivity frequency (rad/s):", omega[indexS])
        print("Peak complementary sensitivity:", Mt)
        print("Peak complementary sensitivity (dB):", 20 * np.log10(Mt))
        print("Peak complementary sensitivity frequency (rad/s):", omega[indexT])

        print("Low-frequency sensitivity:", sigmaS[0])
        print("High-frequency sensitivity:", sigmaS[-1])
        print("Low-frequency complementary sensitivity:", sigmaT[0])
        print("High-frequency complementary sensitivity:", sigmaT[-1])

    return omega, sensitivityResults

def plotSensitivity(omega, sensitivityResults):

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.5), sharex=True)

    colors = ["tab:blue", "tab:orange"]
    styles = ["--", "-"]

    for i, (controllerName, results) in enumerate(sensitivityResults.items()):

        sigmaS = results["sigmaS"]
        sigmaT = results["sigmaT"]

        axes[0].semilogx(omega, 20 * np.log10(np.maximum(sigmaS, 1e-16)), color=colors[i], linestyle=styles[i], linewidth=1.2, label=controllerName)

        axes[1].semilogx(omega, 20 * np.log10(np.maximum(sigmaT, 1e-16)), color=colors[i], linestyle=styles[i], linewidth=1.2, label=controllerName)

    axes[0].set_title("(a) Output Sensitivity")
    axes[1].set_title("(b) Complementary Sensitivity")

    axes[0].set_ylabel(r"$\bar{\sigma}(S)$ (dB)")
    axes[1].set_ylabel(r"$\bar{\sigma}(T)$ (dB)")

    axes[1].set_xlabel("Frequency (rad/s)")

    for ax in axes:

        ax.axhline(0, color="black", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_xlim(omega[0], omega[-1])
        ax.grid(True, which="both", linewidth=0.5, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False)

    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.12, top=0.85, hspace=0.30)

    saveDir.mkdir(parents=True, exist_ok=True)

    fig.savefig(saveDir / "pi_lqi_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(saveDir / "pi_lqi_sensitivity.png", dpi=600, bbox_inches="tight")

def main():

    print("\n" + "=" * 60)
    print("DIRECT CONTROLLER COMPARISON")
    print("=" * 60)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "legend.fontsize": 8,
        "mathtext.fontset": "stix"
    })

    saveDir.mkdir(parents=True, exist_ok=True)

    responses = compareResponses()
    plotComparison(responses)

    print("\n" + "=" * 60)
    print("MIMO SENSITIVITY ANALYSIS")
    print("=" * 60)

    omega, sensitivityResults = sensitivityAnalysis()
    plotSensitivity(omega, sensitivityResults)

    print("\nComparative analysis complete.")

    plt.show(block=True)


if __name__ == "__main__":
    main()
