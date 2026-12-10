import numpy as np

from model.equilibrium import X0, U0
from model.linearization import jacobians, linearize
from model.nonlinear import rhs, output, dynamics


RTOL = 1e-5
ATOL = 1e-8
REL_STEPS = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)


def numerical_jacobian(function, z, z_scale, rel_step):
    z = np.asarray(z, dtype=float)
    z_scale = np.asarray(z_scale, dtype=float)
    f0 = np.asarray(function(z), dtype=float)

    if z.ndim != 1 or f0.ndim != 1 or z_scale.shape != z.shape:
        raise ValueError("Expected one-dimensional vectors and matching scales.")
    if not np.all(np.isfinite(z_scale)) or np.any(z_scale <= 0):
        raise ValueError("All perturbation scales must be finite and positive.")

    J = np.empty((f0.size, z.size))
    for j in range(z.size):
        h = rel_step * z_scale[j]
        z_plus = z.copy()
        z_minus = z.copy()
        z_plus[j] += h
        z_minus[j] -= h

        f_plus = np.asarray(function(z_plus), dtype=float)
        f_minus = np.asarray(function(z_minus), dtype=float)
        if f_plus.shape != f0.shape or f_minus.shape != f0.shape:
            raise ValueError("Function output shape changed during perturbation.")
        if not np.all(np.isfinite(f_plus)) or not np.all(np.isfinite(f_minus)):
            raise ValueError(f"Nonfinite function evaluation in column {j + 1}.")

        # Actual floating-point separation of the perturbed states.
        J[:, j] = (f_plus - f_minus) / (z_plus[j] - z_minus[j])

    return J


def scaled_jacobian(J, input_scale, output_scale):
    return J * input_scale[None, :] / output_scale[:, None]


def compare(analytical, numerical, input_scale, output_scale):
    ja = scaled_jacobian(analytical, input_scale, output_scale)
    jn = scaled_jacobian(numerical, input_scale, output_scale)
    error = np.abs(ja - jn)
    ratio = error / (ATOL + RTOL * np.abs(jn))
    worst = np.unravel_index(np.argmax(ratio), ratio.shape)
    return float(np.max(error)), float(np.max(ratio)), worst


def test_jacobians():
    X = np.asarray(X0, dtype=float).copy()
    U = np.asarray(U0, dtype=float).copy()
    Y = np.asarray(output(X), dtype=float)

    # The nominal values of this benchmark are nonzero. If a different
    # operating point contains zeros, supply physically meaningful scales.
    X_scale = np.abs(X)
    U_scale = np.abs(U)
    Y_scale = np.abs(Y)
    F_scale = np.array([abs(U[2]), abs(U[0]), abs(U[0]), abs(U[2])])
    # A 1-second reference time is implicit for the scaled rate comparisons.
    rate_scale = X_scale / 1.0

    for scale in (X_scale, U_scale, Y_scale, F_scale, rate_scale):
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("Supply positive characteristic scales for zero nominal values.")

    eq_residual = np.linalg.norm(rhs(X, U) / F_scale, ord=np.inf)
    assert eq_residual < 1e-8, f"Equilibrium residual too large: {eq_residual:.3e}"

    F_X, F_U, C, D_all = jacobians(X, U)
    A, B_all, C_lin, D_lin = linearize(X, U)

    # Check that linearize returns the same output Jacobians.
    np.testing.assert_array_equal(C_lin, C)
    np.testing.assert_array_equal(D_lin, D_all)

    # Each entry holds (name, analytical matrix, nonlinear function,
    # nominal independent vector, independent scale, dependent scale).
    cases = (
        ("F_X", F_X, lambda z: rhs(z, U), X, X_scale, F_scale),
        ("F_U", F_U, lambda z: rhs(X, z), U, U_scale, F_scale),
        ("C", C, output, X, X_scale, Y_scale),
        # Output has no U argument: this checks the zero feedthrough
        # returned by jacobians against the current model interface.
        ("D_all", D_all, lambda z: output(X), U, U_scale, Y_scale),
        ("A", A, lambda z: dynamics(z, U), X, X_scale, rate_scale),
        ("B_all", B_all, lambda z: dynamics(X, z), U, U_scale, rate_scale),
    )
    for name, analytical, function, z, in_scale, out_scale in cases:
        expected = (out_scale.size, in_scale.size)
        assert analytical.shape == expected, f"{name}: incorrect shape"
        assert np.all(np.isfinite(analytical)), f"{name}: nonfinite analytical entries"

    print("\nANALYTICAL JACOBIAN VERIFICATION")
    print(f"Equilibrium scaled residual: {eq_residual:.6e}")
    print(f"Scaled comparison tolerances: rtol={RTOL:g}, atol={ATOL:g}")
    print("Entries below are max |scaled analytical - scaled numerical|.")
    print("PASS means every entry of every matrix is within tolerance.\n")
    print(f"{'rel_step':>10}" + "".join(f"{c[0]:>13}" for c in cases) + "    Status")

    records = []
    for step in REL_STEPS:
        results = {}
        for name, analytical, function, z, in_scale, out_scale in cases:
            numerical = numerical_jacobian(function, z, in_scale, step)
            error, ratio, worst = compare(analytical, numerical, in_scale, out_scale)
            results[name] = (numerical, error, ratio, worst)

        passed = all(result[2] <= 1.0 for result in results.values())
        records.append((step, results, passed))
        print(f"{step:10.1e}" + "".join(f"{results[c[0]][1]:13.3e}" for c in cases)
              + ("    PASS" if passed else "    FAIL"))

    # Require agreement at two neighboring relative perturbation sizes,
    # rather than relying on an isolated numerical agreement.
    adjacent = {k for i in range(len(records) - 1)
                if records[i][2] and records[i + 1][2] for k in (i, i + 1)}
    candidates = sorted(adjacent) if adjacent else list(range(len(records)))
    best_index = min(candidates, key=lambda i: max(r[2] for r in records[i][1].values()))
    step, results, _ = records[best_index]

    print(f"\nDetailed comparison at relative step {step:.1e}")
    for name, analytical, function, z, in_scale, out_scale in cases:
        numerical, error, ratio, worst = results[name]
        row, col = worst
        print(f"\n{name}: {'PASS' if ratio <= 1.0 else 'FAIL'}")
        print("Analytical:\n", analytical)
        print("Numerical:\n", numerical)
        print("Difference (analytical - numerical):\n", analytical - numerical)
        print(f"Max scaled absolute error: {error:.6e}")
        print(f"Max error / allowed tolerance: {ratio:.6e}")
        print(f"Worst entry by tolerance: row {row + 1}, column {col + 1}")

    if not adjacent:
        raise AssertionError(
            "Verification failed: no two consecutive perturbation sizes "
            "passed all matrix comparisons. Inspect the reported entries "
            "and the step-size sweep before changing any tolerance."
        )

    print("\nPASS: All six matrices agree at consecutive perturbation sizes.")
    print("This verifies the local derivatives of the implemented model;")
    print("it does not independently validate the underlying plant equations.")

    plot_jacobian_convergence(records, step)

    
def plot_jacobian_convergence(records, best_step):
    import matplotlib.pyplot as plt
    from pathlib import Path

    ordered = sorted(records, key=lambda record: record[0])
    steps = np.array([record[0] for record in ordered])

    labels = {
        "F_X": r"$F_X$",
        "F_U": r"$F_U$",
        "C": r"$C$",
        "A": r"$A$",
        "B_all": r"$B_{\mathrm{all}}$"
    }

    markers = ["o", "s", "^", "D", "v"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "mathtext.fontset": "stix"
    })

    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    # Plot computed Jacobian errors.
    for (name, label), marker in zip(labels.items(), markers):
        errors = np.array([
            record[1][name][1] for record in ordered
        ])

        valid = errors > 0

        ax.loglog(
            steps[valid],
            errors[valid],
            marker=marker,
            markersize=3.5,
            linewidth=1.0,
            label=label
        )

    # Theoretical second-order convergence reference.
    ref_steps = np.array([1e-4, 1e-3])
    a_error = ordered[-1][1]["A"][1]
    ref_errors = 0.25 * a_error * (
        ref_steps / steps[-1]
    )**2

    ax.loglog(
        ref_steps,
        ref_errors,
        "k--",
        linewidth=1.0,
        label=r"$O(\varepsilon^2)$"
    )

    # Selected relative perturbation size.
    ax.axvline(
        best_step,
        color="gray",
        linestyle=":",
        linewidth=1.0,
        label=r"$\varepsilon^*$"
    )

    ax.set_xlabel(r"Relative perturbation size, $\varepsilon$")
    ax.set_ylabel(r"Maximum absolute normalized error, $e_J$")

    ax.grid(True, which="major", linewidth=0.5, alpha=0.4)
    ax.grid(True, which="minor", linewidth=0.3, alpha=0.15)

    ax.legend(loc="best", frameon=True, ncol=2)

    fig.tight_layout()

    # Export publication-quality figures.
    save_dir = Path("figures")
    save_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        save_dir / "jacobian_convergence.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        save_dir / "jacobian_convergence.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.show()

if __name__ == "__main__":
    np.set_printoptions(precision=9, linewidth=130)
    test_jacobians()
