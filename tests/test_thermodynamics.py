import numpy as np

from model.thermodynamics import (
    thermodynamic_properties,
    thermodynamic_derivatives
)

p = 10e6  # Pa
dp_val = [10000, 1000, 100, 10, 1]

phi = thermodynamic_properties(p)
print(phi)

print('Derivaives at different pressure differences')

for dp in dp_val:
   
    phi_prime = thermodynamic_derivatives(p, dp)

    print(f"dp = {dp} Pa")
    print(phi_prime)
    print()



