# Multivariable Control of a Natural-Circulation Drum Boiler

**Andrew J. Rollins | Illinois Institute of Technology | MMAE 543**

## Overview

This project investigates the nonminimum-phase dynamics
of a natural-circulation drum boiler using the Åström
and Bell nonlinear model.

Decentralized PI and observer-based LQI controllers
are designed and compared in terms of reference tracking,
disturbance rejection, control effort, and frequency-domain
sensitivity.

## Dependencies

```bash
pip install numpy scipy matplotlib control iapws
```

## Running the Simulations

From the repository root:

```bash
python -m controllers.pi
python -m controllers.lqi
python -m controllers.observer
python -m simulation.comparison
```

## Results

The observer-based LQI controller reduces the integrated
squared error by 39.59% and the integrated squared control
effort by 6.92%. The PI controller exhibits lower peak
frequency-domain sensitivity.

## Reference

Åström, K. J., and Bell, R. D. (2000).
"Drum-boiler dynamics." Automatica, 36(3), 363–378.
https://doi.org/10.1016/S0005-1098(99)00171-5
