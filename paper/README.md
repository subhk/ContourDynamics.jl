# Circular-patch verification

Run [validate.jl](validate.jl) from the repository root to reproduce the
convergence check described in [the paper](paper.md).

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. --threads=2 paper/validate.jl
```

The script measures the velocity error at the positive horizontal radius
and the relative error of the Hamiltonian for a single circular patch in
an unbounded domain. The Euler and QG patches have unit radius and unit PV
jump. The QG deformation radius is 1. The SQG patch has radius 0.8, jump
1.2 and regularization length 0.3.

## Results

These values were obtained with ContourDynamics 1.0.26 and Julia 1.13.6,
using Float64 on the CPU with two Julia threads. No time stepping or surgery
is involved.

| Model | Nodes | Boundary velocity error (absolute) | Hamiltonian error (relative) |
|-------|------:|-----------------------------------:|-----------------------------:|
| Euler | 64 | 2.84e-07 | 6.17e-06 |
| Euler | 128 | 1.74e-08 | 3.86e-07 |
| QG | 64 | 1.47e-07 | 2.39e-03 |
| QG | 128 | 8.88e-09 | 5.98e-04 |
| SQG | 64 | 2.23e-07 | 2.66e-03 |
| SQG | 128 | 1.40e-08 | 6.66e-04 |

The script compares Euler and QG with analytical circular-patch solutions.
Euler uses the logarithmic Hamiltonian with reference length 1. For SQG it
integrates the exact circular boundary and the overlap area of two disks
using independent midpoint rules with 16,384 and 32,768 points. It checks
that these two references agree and that both reported errors decrease
when the node count doubles for each model.
