import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from model.equilibrium import X0, U0
from model.linearization import linearize
from model.nonlinear import dynamics, output


# Nominal operating point and linearized model.
X0 = np.asarray(X0, dtype=float)
U0 = np.asarray(U0, dtype=float)
Y0 = np.asarray(output(X0), dtype=float)
A, B_all, C, D_all = linearize(X0, U0)

X_scale = np.abs(X0)
U_scale = np.abs(U0)
Y_scale = np.abs(Y0)

T_FINAL = 120.0
T_EVAL = np.linspace(0.0, T_FINAL, 601)
RTOL = 1e-10
ATOL = 1e-12
MAX_STEP = 5.0
EQUILIBRIUM_TOL = 1e-8
PERTURBATIONS = (1e-4, 1e-3, 1e-2, 5e-2)
INPUT_NAMES = ("Q", "q_f", "q_s")
STATE_NAMES = ("V_wt", "p", "alpha_r", "V_sd")
FIGURES = Path(__file__).resolve().parents[1] / "figures"


def simulate(delta_X, delta_U, rtol=RTOL, atol=ATOL, max_step=MAX_STEP):
    """Compare trajectories for a constant input step and initial-state offset."""
    delta_X = np.asarray(delta_X, dtype=float)
    delta_U = np.asarray(delta_U, dtype=float)
    U = U0 + delta_U
    z0 = delta_X / X_scale

    # Integrate dimensionless perturbations to avoid mixed-unit tolerances.
    def nonlinear_system(t, z):
        X = X0 + X_scale * z
        return np.asarray(dynamics(X, U), dtype=float) / X_scale

    def linear_system(t, z):
        x = X_scale * z
        return (A @ x + B_all @ delta_U) / X_scale

    options = dict(method="DOP853", t_eval=T_EVAL, rtol=rtol,
                   atol=atol, max_step=max_step)
    nl = solve_ivp(nonlinear_system, (0.0, T_FINAL), z0, **options)
    lin = solve_ivp(linear_system, (0.0, T_FINAL), z0, **options)

    for name, solution in (("Nonlinear", nl), ("Linearized", lin)):
        if not solution.success or solution.t.size != T_EVAL.size:
            raise RuntimeError(f"{name} integration failed: {solution.message}")
        if not np.all(np.isfinite(solution.y)):
            raise RuntimeError(f"{name} integration produced nonfinite values.")

    X_nl = X0[:, None] + X_scale[:, None] * nl.y
    x = X_scale[:, None] * lin.y
    X_l = X0[:, None] + x
    Y_nl = np.column_stack([output(X) for X in X_nl.T])
    Y_l = Y0[:, None] + C @ x + (D_all @ delta_U)[:, None]

    error_X = nl.y - lin.y
    error_Y = (Y_nl - Y_l) / Y_scale[:, None]
    if not np.all(np.isfinite(error_Y)):
        raise RuntimeError("Nonfinite output trajectory error.")

    return dict(t=T_EVAL, X_nl=X_nl, X_l=X_l, Y_nl=Y_nl, Y_l=Y_l,
                error_X=error_X, error_Y=error_Y,
                E_X=float(np.max(np.abs(error_X))),
                E_Y=float(np.max(np.abs(error_Y))),
                delta_X=delta_X.copy(), delta_U=delta_U.copy())


def test_equilibrium():
    result = simulate(np.zeros(X0.size), np.zeros(U0.size))
    print("\nEQUILIBRIUM VERIFICATION")
    print(f"State error:  {result['E_X']:.6e}")
    print(f"Output error: {result['E_Y']:.6e}")
    if max(result["E_X"], result["E_Y"]) >= EQUILIBRIUM_TOL:
        raise AssertionError("Nominal equilibrium drift exceeds tolerance.")
    print("PASS: Nominal equilibrium preserved.")
    return result


def run_perturbations(kind, names, scales):
    records = {}
    print(f"\n{kind.upper()} PERTURBATION VERIFICATION")
    print(f"{'Variable':>10} {'Magnitude':>12} {'E_X':>14} {'E_Y':>14}")
    for j, name in enumerate(names):
        for gamma in PERTURBATIONS:
            delta_X = np.zeros(X0.size)
            delta_U = np.zeros(U0.size)
            if kind == "input":
                delta_U[j] = gamma * scales[j]
            else:
                delta_X[j] = gamma * scales[j]
            try:
                result = simulate(delta_X, delta_U)
            except Exception as exc:
                raise RuntimeError(f"Case {kind}/{name}, gamma={gamma:g} failed") from exc
            records[(name, gamma)] = result
            print(f"{name:>10} {gamma:12.1e} "
                  f"{result['E_X']:14.6e} {result['E_Y']:14.6e}", flush=True)
    return records


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=600, bbox_inches="tight")


def plot_input_responses(records, gamma=1e-2):
    fig, axes = plt.subplots(3, 2, figsize=(7.16, 6.0), sharex=True)
    titles = ("Heat input", "Feedwater flow", "Steam flow")
    for i, (name, title) in enumerate(zip(INPUT_NAMES, titles)):
        result = records[(name, gamma)]
        for j, (scale, label) in enumerate(((1e3, r"$\Delta p$ (kPa)"),
                                             (1e-2, r"$\Delta \ell$ (cm)"))):
            ax = axes[i, j]
            ax.plot(result["t"], (result["Y_nl"][j] - Y0[j]) / scale,
                    linewidth=1.5, label="Nonlinear")
            ax.plot(result["t"], (result["Y_l"][j] - Y0[j]) / scale,
                    "--", linewidth=1.2, label="Linearized")
            ax.set_title(title)
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.25)
    for ax in axes[-1, :]:
        ax.set_xlabel("Time (s)")
    axes[0, 0].legend(loc="best")
    fig.tight_layout()
    save_figure(fig, "time_domain_input_responses")
    return fig


def plot_trajectory_convergence(records):
    gammas = np.asarray(PERTURBATIONS)
    E_X = np.array([max(r["E_X"] for (_, g), r in records.items() if g == gamma)
                    for gamma in gammas])
    E_Y = np.array([max(r["E_Y"] for (_, g), r in records.items() if g == gamma)
                    for gamma in gammas])
    print("\nTRAJECTORY CONVERGENCE (maximum across seven directions)")
    print(f"{'Magnitude':>12} {'E_X':>14} {'E_Y':>14}")
    for gamma, ex, ey in zip(gammas, E_X, E_Y):
        print(f"{gamma:12.1e} {ex:14.6e} {ey:14.6e}")

    def order(errors, i):
        if errors[i] <= 0 or errors[i + 1] <= 0:
            return np.nan
        return np.log(errors[i + 1] / errors[i]) / np.log(gammas[i + 1] / gammas[i])

    print("\nObserved convergence orders:")
    for i in range(len(gammas) - 1):
        print(f"{gammas[i]:.1e} to {gammas[i+1]:.1e}: "
              f"r_X = {order(E_X, i):.4f}, r_Y = {order(E_Y, i):.4f}")

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for errors, marker, label in ((E_X, "o-", r"$E_X$"), (E_Y, "s-", r"$E_Y$")):
        valid = errors > 0
        ax.loglog(gammas[valid], errors[valid], marker, markersize=4,
                  linewidth=1.1, label=label)
    # Guide slope only; no fitting or hardcoded numerical results.
    if E_X[1] > 0:
        ref = 0.5 * E_X[1] * (gammas / gammas[1])**2
        ax.loglog(gammas, ref, "k--", linewidth=1.0, label=r"$O(\gamma^2)$")
    ax.set_xlabel(r"Relative perturbation magnitude, $\gamma$")
    ax.set_ylabel("Maximum normalized trajectory error")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    save_figure(fig, "trajectory_convergence")
    return fig


def export_results(equilibrium, records):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / "time_domain_errors.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "gamma", "E_X", "E_Y"])
        writer.writerow(["equilibrium", 0, equilibrium["E_X"], equilibrium["E_Y"]])
        for (name, gamma), result in records.items():
            writer.writerow([name, gamma, result["E_X"], result["E_Y"]])
    print(f"\nSaved numerical results: {path}")


def check_refinement(records):
    """Compare measured error trajectories under tighter solver settings."""
    print("\nSOLVER REFINEMENT CHECK")
    print(f"{'Case':>10} {'Magnitude':>12} {'Change_X':>14} {'Change_Y':>14}")
    for (name, gamma), original in records.items():
        refined = simulate(original["delta_X"], original["delta_U"],
                           rtol=RTOL / 10, atol=ATOL / 10, max_step=MAX_STEP / 2)
        change_X = np.max(np.abs(refined["error_X"] - original["error_X"]))
        change_Y = np.max(np.abs(refined["error_Y"] - original["error_Y"]))
        print(f"{name:>10} {gamma:12.1e} {change_X:14.6e} {change_Y:14.6e}", flush=True)
    print("Compare these changes with the corresponding baseline errors.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Display both saved figures.")
    parser.add_argument("--refine", action="store_true", help="Repeat all cases with tighter integration settings.")
    args = parser.parse_args()

    np.set_printoptions(precision=9, linewidth=130)
    plt.rcParams.update({"font.family": "serif", "font.size": 9,
                         "mathtext.fontset": "stix", "legend.fontsize": 8})
    print("\nSTARTING TIME-DOMAIN VERIFICATION", flush=True)
    for scale in (X_scale, U_scale, Y_scale):
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("Characteristic scales must be finite and positive.")

    equilibrium = test_equilibrium()
    input_records = run_perturbations("input", INPUT_NAMES, U_scale)
    state_records = run_perturbations("state", STATE_NAMES, X_scale)
    records = {**input_records, **state_records}
    export_results(equilibrium, records)
    plot_input_responses(input_records)
    plot_trajectory_convergence(records)
    if args.refine:
        check_refinement(records)
    print(f"\nFigures saved in: {FIGURES}")
    print("TIME-DOMAIN VERIFICATION RUN COMPLETE")
    print("Inspect trajectory errors and convergence before concluding verification passed.")
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
