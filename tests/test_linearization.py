
import numpy as np

from model.equilibrium import X0, U0

from model.linearization import (
    jacobians,
    linearize
)

from model.nonlinear import stateRelations


# Evaluate analytical Jacobians
F_X, F_U, C, D_all = jacobians(X0, U0)

# Evaluate state-space matrices
A, B_all, C, D_all = linearize(X0, U0)

# Evaluate equilibrium mass matrix
M0 = stateRelations(X0)


# Display Jacobians
print("\nState Jacobian F_X:")
print(F_X)

print("\nInput Jacobian F_U:")
print(F_U)


# Display state-space matrices
print("\nState matrix A:")
print(A)

print("\nInput matrix B_all:")
print(B_all)

print("\nOutput matrix C:")
print(C)

print("\nFeedthrough matrix D_all:")
print(D_all)


# Matrix dimension verification
assert F_X.shape == (4, 4)
assert F_U.shape == (4, 3)

assert A.shape == (4, 4)
assert B_all.shape == (4, 3)
assert C.shape == (2, 4)
assert D_all.shape == (2, 3)


# Verify state-space matrix construction
print("\nState matrix residual:")
print(M0 @ A - F_X)

print("\nInput matrix residual:")
print(M0 @ B_all - F_U)


# Verify finite matrix entries
assert np.all(np.isfinite(A))
assert np.all(np.isfinite(B_all))
assert np.all(np.isfinite(C))
assert np.all(np.isfinite(D_all))

print("\nMatrix dimension and finite-value checks passed.")


