# Nonlinear model verification

import numpy as np

from model import parameters as par

from model.nonlinear import (
    stateRelations,
    rhs,
    output,
    dynamics
)

# State Vector test, values from Emara-Shabaik et al. Table 2

V_wt = 57.1 # m^3
p = 8.5e6 #Pa
alpha_r = 0.051 # dinemsionless
V_sd = 4.9 # m^3

X = np.array([V_wt, p, alpha_r, V_sd])

M = stateRelations(X)

print(M)
print('Dimensions ' , M.shape)
print('Rank ' , np.linalg.matrix_rank(M))

# RHS matrix test, values from Emara-Shabaik et al. Table 2

Q = 85.9e6 # W
q_f = 49.9 # kg/s
q_s = 49.9 # kg/s

U = np.array([Q, q_f, q_s])

F = rhs(X, U)

print(F)
print('Dimensions ' , F.shape)
print('Finite ' , np.isfinite(F))

#Output Vector test,values from Emara-Shabaik et al. Table 2

Y = output(X)

if Y[0] == p:
    firstOutDim = True
else:
    firstOutDim = False


print(Y)
print('Dimensions ' , Y.shape)
print('First Component Match Pressure: ' , firstOutDim)

# State Derivatives

X_dot = dynamics(X, U)

print(X_dot)
print('Dimensions ' , X_dot.shape)
print('Rank ' , np.linalg.matrix_rank(X_dot))

# Residual

R = M @ X_dot - F

print(R)
