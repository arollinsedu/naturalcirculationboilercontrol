# Open-loop stability analysis
import numpy as np

from model.equilibrium import X0, U0
from model.linearization import mimo_system

# Evaluate linearized system
A, B, C, D, E, D_d = mimo_system(X0, U0)

# Calculate eigenvalues
eigenvalues = np.linalg.eigvals(A)

print("\nOpen Loop Stability")

print("\nState matrix A:")
print(A)

print("\nEigenvalues:")
print(eigenvalues)

# Numerical tolerance
tol = 1e-10

# Classify eigenvalues
for i, eig in enumerate(eigenvalues):

    if eig.real > tol:
        status = "Unstable"

    elif eig.real < -tol:
        status = "Stable"

    else:
        status = "Marginal mode"

    print(f"\nEigenvalue {i + 1}: {eig:.9e}")
    print(f"Classification: {status}")

    if abs(eig.real) > tol:
        tau = 1 / abs(eig.real)
        print(f"Time constant: {tau:.6f} s")

# Overall system stability
if np.any(eigenvalues.real > tol):
    print("\nSystem is open-loop unstable.")

elif np.all(eigenvalues.real < -tol):
    print("\nSystem is asymptotically stable.")

else:
    print("\nMarginal modes require further analysis.")