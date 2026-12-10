import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from model.linearization import mimo_system
import model.equilibrium
from model.linearization import jacobians
from model.nonlinear import stateRelations
import control as ct

# Eigenvalues of A
# The real parts of the eigenvalues must be examined for stablility, Re < 0 stable, Re = o marginally stable, Re > 0, unstable
X0 = model.equilibrium.X0
U0 = model.equilibrium.U0
Y0 = model.equilibrium.Y0

A, B, C, D, E, D_d = mimo_system(X0, U0)

# A - state matrix, 4x4
# B - input matrix, 4x2
# C - output matrix, 2x4
# D - direct feedthrough matrix, 2x2
# E - disturbance input matrix, 4x1
# D_d - disturbance feedthrough matrix, 2x1

eigenvals = np.linalg.eigvals(A)
print(eigenvals)

tol = 1e-10 # numerical tolerance

for eigenval in eigenvals:
    real_comp = eigenval.real

    if real_comp < -tol:
        print(f'Eigenvalue: {eigenval}, stable')
    elif real_comp > tol:
        print(f'Eigenvalue: {eigenval}, unstable')
    else:
        print(f'Eigenvalue: {eigenval}, marginally stable')

#characteristic time
for eigenval in eigenvals:

    real_comp = eigenval.real

    if real_comp == 0:
        tau = np.inf
    else:
        tau = 1 / abs(real_comp)

    print(f'Eigenvalue: {eigenval:.8e} \nCorresponding Characteristic Time: {tau:.4f}s \n')

F_X0, F_U0, C0, D_all0 = jacobians(X0, U0)

M0 = stateRelations(X0)

F_X = F_X0.copy()

#Set partial F2 partial p to zero to investigate the instability
F_X[1,1] = 0

Anew = np.linalg.solve(M0, F_X)
Anew_eigenvals = np.linalg.eigvals(Anew)

for eigenval in Anew_eigenvals:
    real_comp = eigenval.real

    if real_comp < -tol:
        print(f'{eigenval}, stable')
    elif real_comp > tol:
        print(f'{eigenval}, unstable')
    else:
        print(f'{eigenval}, marginally stable')

# Need to plot the 2 arrays of eigenvalues as pole plot
x = eigenvals.real
y = eigenvals.imag


#Controllability and Stability
# Need to normalize state space rep since the state and input vary in magnitudes a lot
#Scaling matricies
S_X = np.diag(abs(X0))
S_u = np.diag(abs(U0[1:3]))
S_Y = np.diag(abs(Y0))
S_d = abs(U0[0])

A_bar = np.linalg.inv(S_X) @ A @ S_X
B_bar = np.linalg.inv(S_X) @ B @ S_u
C_bar = np.linalg.inv(S_Y) @ C @ S_X
D_bar = np.linalg.inv(S_Y) @ D @ S_u
E_bar = (np.linalg.inv(S_X) @ E.reshape(4, 1)) * S_d

#controllability maxtrix
Co = np.hstack((B_bar, A_bar @ B_bar, np.linalg.matrix_power(A_bar, 2) @ B_bar, np.linalg.matrix_power(A_bar, 3) @ B_bar))
#Rank and singular values
Co_rank = np.linalg.matrix_rank(Co)
Co_singval = np.linalg.svd(Co, compute_uv=False)

print("Controllability matrix:")
print(Co)

print(f"\nMatrix dimensions: {Co.shape}")
print(f"Matrix rank: {Co_rank}")
print(f"Singular values: {Co_singval}")

n = A_bar.shape[0]

if Co_rank == n:
    print("The system is completely controllable.")
else:
    print("The system is not completely controllable.")

#condition number: how sensitive a matrix's numerical calulations are to perturbations
Co_cond = np.linalg.cond(Co)
print(f"Condition number: {Co_cond:.6f}")

#Observability and Detectability 
Ob = np.vstack((C_bar, C_bar @ A_bar, C_bar @ np.linalg.matrix_power(A_bar, 2), C_bar @ np.linalg.matrix_power(A_bar,3 )))
Ob_rank = np.linalg.matrix_rank(Ob)
Ob_singval = np.linalg.svd(Ob, compute_uv=False)

print("Observability matrix:")
print(Ob)

print(f"\nMatrix dimensions: {Ob.shape}")
print(f"Matrix rank: {Ob_rank}")
print(f"Singular values: {Ob_singval}")

#Transfer Function
sys = ct.ss(A, B, C, D) #makes an object that represents a state space system
G = ct.ss2tf(sys) # converts to transfer functions
print(G)

print(G.num)
print(G.den)

#Normalizde transfer function matrix
sys_bar = ct.ss(A_bar, B_bar, C_bar, D_bar)
G_bar = ct.ss2tf(sys_bar)

print('Normalized Transfer Function Matrix')
print(G_bar)

#Disturbance transfer function matrix
sys_d = ct.ss(A, E, C, D_d)
G_d = ct.ss2tf(sys_d)

print('Disturbance Transfer Function matrix')
G_d = ct.ss2tf(sys_d)

np.set_printoptions(precision=15)

print("\nDimensional transfer function coefficients:")
print("Numerators:", G.num)
print("Denominators:", G.den)

print("\nNormalized transfer function coefficients:")
print("Numerators:", G_bar.num)
print("Denominators:", G_bar.den)

print("\nDisturbance transfer function coefficients:")
print("Numerators:", G_d.num)
print("Denominators:", G_d.den)

#Pole-Zero Analysis, P(s) is denominator of transfer function, N(s) is numerator
poles = np.roots(G.den[0][0]) # P(s) = 0

# input channel zeros
zeros_11 = np.roots(G.num[0][0]) # N_11 = 0
zeros_12 = np.roots(G.num[0][1]) # N_12 = 0
zeros_21 = np.roots(G.num[1][0]) # N_21 = 0
zeros_22 = np.roots(G.num[1][1]) # N_22 = 0

# Disturbance channel zeros
zeros_d1 = np.roots(G_d.num[0][0]) #N_d,1 = 0
zeros_d2 = np.roots(G_d.num[1][0]) # N_d,2 = 0

print("\nManipulated Input Channel Zeros:")
print("G11:", zeros_11)
print("G12:", zeros_12)
print("G21:", zeros_21)
print("G22:", zeros_22)

print("\nDisturbance Channel Zeros:")
print("Gd1:", zeros_d1)
print("Gd2:", zeros_d2)

# Pole-zero cancellation verification

channel_zeros = {
    "G11": zeros_11,
    "G12": zeros_12,
    "G21": zeros_21,
    "G22": zeros_22,
    "Gd1": zeros_d1,
    "Gd2": zeros_d2
}

print("\nPole-Zero Distances")

for channel, zeros in channel_zeros.items():

    print(f"\n{channel}")

    for zero in zeros:

        distances = np.abs(zero - poles)
        nearest_pole = poles[np.argmin(distances)]
        min_distance = np.min(distances)

        print(f"Zero: {zero}")
        print(f"Nearest pole: {nearest_pole}")
        print(f"Separation: {min_distance:.8e}")


# MIMO Transmission Zero Analysis

transmission_zeros = ct.zeros(sys_bar)

print("\nMIMO Transmission Zeros:")
print(transmission_zeros)

# Rosenbrock system matrix at s = 0

R0 = np.block([
    [-A_bar, -B_bar],
    [C_bar, D_bar]
])

R0_rank = np.linalg.matrix_rank(R0)

print("\nRosenbrock Matrix at Origin:")
print(R0)

print(f"Matrix dimensions: {R0.shape}")
print(f"Matrix rank: {R0_rank}")
print("Singular values:", np.linalg.svd(R0, compute_uv=False))

# Verify MIMO transmission zeros

for z in transmission_zeros:

    R_z = np.block([
        [z * np.eye(n) - A_bar, -B_bar],
        [C_bar, D_bar]
    ])

    R_z_rank = np.linalg.matrix_rank(R_z)
    R_z_sv = np.linalg.svd(R_z, compute_uv=False)

    print(f"\nTransmission zero: {z}")
    print(f"Rosenbrock matrix rank: {R_z_rank}")
    print(f"Smallest singular value: {R_z_sv[-1]:.8e}")

#RGA numerical calculation
#can not calculate at zero, need to define a range of values
omega = np.logspace(-6, 1, 1000)

RGA = np.zeros((len(omega), 2, 2), dtype=complex)
I = np.identity(4)

for k, w in enumerate(omega):

    s = 1j * w

    # Normalized transfer function matrix
    G = C_bar @ np.linalg.solve(s * I - A_bar, B_bar) + D_bar

    # Relative gain array
    RGA[k] = G * np.linalg.inv(G).T

lambda_11 = RGA[:, 0, 0]
lambda_12 = RGA[:, 0, 1]
lambda_21 = RGA[:, 1, 0]
lambda_22 = RGA[:, 1, 1]

row_error = np.max(
    np.abs(np.sum(RGA, axis=2) - 1)
)

col_error = np.max(
    np.abs(np.sum(RGA, axis=1) - 1)
)

print("Maximum row-sum error:", row_error)
print("Maximum column-sum error:", col_error)

# Low-frequency approximation
print("\nLow-frequency RGA:")
print(RGA[0])

def main():

    
    #plot code generated by ChatGPT
    # ============================================================
    # OPEN-LOOP POLE DISTRIBUTION
    # ============================================================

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

    # Full analytical linearization
    ax.scatter(
        eigenvals.real,
        eigenvals.imag,
        marker="x",
        s=35,
        linewidths=1.4,
        color="tab:blue",
        label="Full linearization",
        zorder=4
    )

    # Modified analytical linearization
    ax.scatter(
        Anew_eigenvals.real,
        Anew_eigenvals.imag,
        marker="o",
        s=65,
        linewidths=1.1,
        facecolors="none",
        edgecolors="tab:orange",
        label=r"$\partial F_2/\partial p=0$",
        zorder=3
    )

    # Real and imaginary axes
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=0.6)

    ax.set_xlabel(r"$\mathrm{Re}(\lambda)$ [s$^{-1}$]")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda)$ [s$^{-1}$]")

    # Main axis limits
    ax.set_xlim(-0.165, 0.025)
    ax.set_ylim(-0.025, 0.025)

    ax.set_xticks([-0.15, -0.10, -0.05, 0])
    ax.set_yticks([-0.02, -0.01, 0, 0.01, 0.02])

    ax.grid(True, linewidth=0.5, alpha=0.25)

    ax.legend(
        loc="lower left",
        frameon=True,
        framealpha=1.0,
        edgecolor="lightgray"
    )

    # ============================================================
    # MAGNIFIED REGION NEAR THE ORIGIN
    # ============================================================

    axins = ax.inset_axes([0.43, 0.57, 0.52, 0.37])

    # Original eigenvalues
    axins.scatter(
        eigenvals.real,
        eigenvals.imag,
        marker="x",
        s=35,
        linewidths=1.4,
        color="tab:blue",
        zorder=4
    )

    # Modified eigenvalues
    axins.scatter(
        Anew_eigenvals.real,
        Anew_eigenvals.imag,
        marker="o",
        s=65,
        linewidths=1.1,
        facecolors="none",
        edgecolors="tab:orange",
        zorder=3
    )

    # Inset axes
    axins.axhline(0, color="black", linewidth=0.6)
    axins.axvline(0, color="black", linewidth=0.6)

    axins.set_xlim(-1e-4, 4e-4)
    axins.set_ylim(-1e-4, 1e-4)

    axins.set_xticks([0, 2e-4, 4e-4])
    axins.set_yticks([])

    axins.ticklabel_format(
        axis="x",
        style="sci",
        scilimits=(0, 0),
        useMathText=True
    )

    axins.tick_params(labelsize=7)
    axins.grid(True, linewidth=0.4, alpha=0.25)

    axins.set_title(
        "Vicinity of origin",
        fontsize=7,
        pad=3
    )

    # Indicate the magnified region
    ax.indicate_inset_zoom(
        axins,
        edgecolor="gray",
        linewidth=0.7,
        alpha=0.7
    )

    # Identify the double zero of the modified model
    axins.annotate(
        r"$0$ (double)",
        xy=(0, 0),
        xytext=(0.05, 0.15),
        textcoords="axes fraction",
        fontsize=7
    )

    # Identify the unstable eigenvalue
    axins.annotate(
        r"$\lambda_u$",
        xy=(max(eigenvals.real), 0),
        xytext=(0.72, 0.65),
        textcoords="axes fraction",
        fontsize=8,
        arrowprops={
            "arrowstyle": "->",
            "linewidth": 0.6
        }
    )

    # ============================================================
    # FIGURE EXPORT
    # ============================================================

    fig.tight_layout()

    save_dir = Path("figures")
    save_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        save_dir / "open_loop_poles.pdf",
        bbox_inches="tight",
        pad_inches=0.04
    )

    fig.savefig(
        save_dir / "open_loop_poles.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04
    )



    # ============================================================
    # ============================================================
    # INDIVIDUAL CHANNEL POLE-ZERO DISTRIBUTIONS
    # Plotting code generated with ChatGPT assistance
    # ============================================================

    # Identify unstable pole
    p_u = poles[np.argmax(poles.real)]

    # Analytically reduced pressure channels
    pressure_poles = np.array([p_u])
    pressure_zeros = np.array([])

    # Heat-input-to-water-level channel:
    # Remove canceled integrating pole and numerator root
    poles_d2 = np.delete(
        poles, np.argmin(np.abs(poles))
    )

    zeros_d2_reduced = np.delete(
        zeros_d2, np.argmin(np.abs(zeros_d2))
    )

    # Channel definitions
    channels = [
        ("Feedwater to Pressure", pressure_poles, pressure_zeros),
        ("Feedwater to Water Level", poles, zeros_21),

        ("Steam Flow to Pressure", pressure_poles, pressure_zeros),
        ("Steam Flow to Water Level", poles, zeros_22),

        ("Heat Input to Pressure", pressure_poles, pressure_zeros),
        ("Heat Input to Water Level", poles_d2, zeros_d2_reduced)
    ]

    # ============================================================
    # FIGURE FORMATTING
    # ============================================================

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "mathtext.fontset": "stix"
    })

    fig_channels, axes = plt.subplots(
        3, 2,
        figsize=(7.16, 5.8),
        sharex=True,
        sharey=True
    )

    # ============================================================
    # INDIVIDUAL CHANNEL PLOTS
    # ============================================================

    for i, (title, channel_poles, channel_zeros) in enumerate(channels):

        ax = axes.flat[i]

        # Shade right-half complex plane
        ax.axvspan(
            0, 0.09,
            color="tab:red",
            alpha=0.05
        )

        # Plot poles
        ax.scatter(
            channel_poles.real,
            channel_poles.imag,
            marker="x",
            color="tab:blue",
            s=35,
            linewidths=1.4,
            label="Poles",
            zorder=4
        )

        # Plot zeros
        ax.scatter(
            channel_zeros.real,
            channel_zeros.imag,
            marker="o",
            facecolors="none",
            edgecolors="tab:orange",
            s=55,
            linewidths=1.3,
            label="Zeros",
            zorder=5
        )

        # Real and imaginary axes
        ax.axhline(0, color="black", linewidth=0.6)
        ax.axvline(0, color="black", linewidth=0.6)

        # Main plot limits
        ax.set_xlim(-0.335, 0.09)
        ax.set_ylim(-0.025, 0.025)

        ax.set_xticks([-0.3, -0.2, -0.1, 0])
        ax.set_yticks([-0.02, -0.01, 0, 0.01, 0.02])

        ax.set_title(
            f"({chr(97+i)}) {title}",
            pad=6
        )

        ax.grid(
            True,
            linewidth=0.5,
            alpha=0.25
        )

        # ========================================================
        # IDENTIFY UNSTABLE PRESSURE POLES
        # ========================================================

        if i in [0, 2, 4]:

            ax.annotate(
                r"$p_u=2.43\times10^{-4}$",
                xy=(p_u.real, p_u.imag),
                xytext=(-0.17, 0.012),
                fontsize=8,
                arrowprops={
                    "arrowstyle": "->",
                    "linewidth": 0.6
                }
            )

        # ========================================================
        # MAGNIFY NEAR-CANCELING DYNAMICS
        # ========================================================

        if i in [1, 3]:

            # Higher inset position to prevent overlapping labels
            axins = ax.inset_axes([
                0.43, 0.68, 0.53, 0.26
            ])

            # Scale real-axis coordinates by 10^4
            # to avoid overlapping scientific notation labels
            axins.scatter(
                channel_poles.real * 1e4,
                channel_poles.imag,
                marker="x",
                color="tab:blue",
                s=25,
                linewidths=1.2,
                zorder=4
            )

            axins.scatter(
                channel_zeros.real * 1e4,
                channel_zeros.imag,
                marker="o",
                facecolors="none",
                edgecolors="tab:orange",
                s=40,
                linewidths=1.2,
                zorder=5
            )

            axins.axhline(
                0,
                color="black",
                linewidth=0.5
            )

            axins.axvline(
                0,
                color="black",
                linewidth=0.5
            )

            # Feedwater-to-water-level:
            # magnify the near-canceling RHP pole and zero
            if i == 1:

                axins.set_xlim(2.35, 2.55)
                axins.set_xticks([2.35, 2.45, 2.55])

            # Steam-to-water-level:
            # retain the integrating pole in the inset
            else:

                axins.set_xlim(-0.5, 3.1)
                axins.set_xticks([0, 1, 2, 3])

            axins.set_ylim(-1e-4, 1e-4)
            axins.set_yticks([])

            axins.tick_params(
                axis="x",
                labelsize=6,
                pad=1
            )

            axins.grid(
                True,
                linewidth=0.4,
                alpha=0.2
            )

            # Explicit axis scaling label inside inset
            axins.text(
                0.03, 0.94,
                r"$\times10^{-4}$ s$^{-1}$",
                transform=axins.transAxes,
                fontsize=6,
                verticalalignment="top"
            )

    # ============================================================
    # COMMON LABELS AND LEGEND
    # ============================================================

    fig_channels.supxlabel(
        r"$\mathrm{Re}(s)$ [s$^{-1}$]",
        fontsize=10,
        y=0.035
    )

    fig_channels.supylabel(
        r"$\mathrm{Im}(s)$ [s$^{-1}$]",
        fontsize=10,
        x=0.025
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig_channels.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=False
    )

    # Explicit subplot spacing
    fig_channels.subplots_adjust(
        left=0.12,
        right=0.98,
        bottom=0.12,
        top=0.89,
        hspace=0.34,
        wspace=0.08
    )

    # ============================================================
    # FIGURE EXPORT
    # ============================================================

    save_dir = Path("figures")
    save_dir.mkdir(parents=True, exist_ok=True)

    fig_channels.savefig(
        save_dir / "channel_pole_zero.pdf",
        bbox_inches="tight",
        pad_inches=0.04
    )

    fig_channels.savefig(
        save_dir / "channel_pole_zero.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04
    )

    # Plot frequency-dependent relative gains
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.semilogx(
        omega, np.abs(lambda_11 - 1),
        label="Diagonal pairing",
        linewidth=1.8
    )

    ax.semilogx(
        omega, np.abs(lambda_12 - 1),
        label="Off-diagonal pairing",
        linewidth=1.8
    )

    ax.set_xlabel(r"Frequency, $\omega$ (rad/s)")
    ax.set_ylabel(r"Relative gain deviation, $|\lambda_{ij}-1|$")
    ax.set_title("Frequency-Dependent Relative Gain Array")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig("RGA_frequency_response.pdf", bbox_inches="tight")

    plt.show()

if __name__ == "__main__":
    main()