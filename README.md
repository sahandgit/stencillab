# StencilLab | Matrix-free diffusion solver

A reproducible C++17/OpenMP and Python numerical software lab for heterogeneous steady-state diffusion/heat transport. It compares a native matrix-free preconditioned conjugate gradient (PCG) solver with an independently assembled SciPy CSR operator at a common true relative residual threshold. It focuses on numerical correctness, memory structure and measured performance rather than assumed parallel speedup.

**Portfolio disclosure:** This is an AI-assisted technical portfolio prototype prepared for Sahand Nikzat; not employer experience, a peer-reviewed publication, or a demonstrated new mathematical method. All reported results are reproducible synthetic experiments, not production workload guarantees.

## Reproduce

Linux, GNU C++ with OpenMP, Python 3.10+, NumPy, SciPy, Matplotlib.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
make build
make test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m stencillab --sizes 32 64 128 256 --threads 1 2 --repeats 2 --output results
```

A source checkout and `make build` are required; the native library is not distributed in a wheel. The Python API may be called directly from the checkout:

```python
from stencillab import faces, solve, manufactured
exact, rhs = manufactured(63)
x, residual_history = solve(*faces(63), rhs, threads=2, rtol=1e-9)
```

## Design and mathematics

Solve `-div(k grad u)=f` on the unit square with homogeneous Dirichlet boundaries. The uniform grid consists of n² interior points, h=1/(n+1). Positive face coefficients are sampled from a smooth, configurable conductivity field. Face weights already include h^-2. For cell i, the matrix-free action sums `w_ij(u_i-u_j)` over four neighbors, including zero-valued exterior neighbors. Sharing each interior face weight between adjacent cells ensures symmetry. Discrete energy is the sum of weighted squared differences over unique interior edges plus weighted squared values on boundary edges; it is positive for every nonzero interior vector because the boundary anchors the grid graph.

The C++ kernel uses contiguous double arrays, row-major traversal and static OpenMP scheduling. The solver uses optional diagonal (Jacobi) preconditioning, OpenMP reductions, and a residual-recompute/restart policy selectable by interval. An additional true-residual recomputation always occurs before declaring convergence; this addresses recursive residual drift, but resets search direction on the correction. Periodic restarts can increase work; the default is disabled. Python validates array layout and coefficient positivity, then calls the shared library using ctypes. The independent reference constructs CSR contributions one edge at a time, rather than calling the stencil kernel.

The grid refinement test uses the continuous exact solution u(x,y)=sin(2πx) sin(πy), f=5π²u for k=1; the expected discretization error is second order. For variable coefficients, the independent CSR comparison checks operator and solution correctness (not continuous-PDE convergence). The benchmark excludes mesh creation/CSR setup, includes native allocations and input validation, uses warmed calls and records individual samples and median. Timing should be interpreted in context of the recorded platform; requested OpenMP thread count is not proof of physical core allocation.

## Results

![Reproducible benchmark](results/benchmark.png)

See [machine-readable benchmark data](results/benchmark.json) for convergence, measured times, all requested thread counts, residuals, iterations and independent CSR agreement. Numerical results include common-residual gates and an explicit preconditioning contrast sweep.

### Measured example

| Grid | Interior unknowns | SciPy CSR, seconds | Native 1 thread, seconds | Native 2 threads, seconds |
|---|---:|---:|---:|---:|
| 32×32 | 1,024 | 0.0244 | 0.00310 | 0.0144 |
| 64×64 | 4,096 | 0.0885 | 0.0276 | 0.0230 |
| 128×128 | 16,384 | 0.0756 | 0.0559 | 0.257 |
| 256×256 | 65,536 | 0.727 | 0.560 | 0.461 |

Two warm timed runs on a shared Linux x86-64 environment with nine visible CPUs; not a controlled hardware performance study. Two-thread performance was worse on the 32 and 128 grids, better on the 64 and 256 grids. Each solver had identical iteration counts and final residual below 1e-8; relative native–CSR solution differences were below 7e-15. Grid refinement reduced relative error from 1.099e-2 to 1.707e-4 (approximately fourfold per halving of grid spacing). At conductivity contrast 1000, Jacobi preconditioning reduced 1,101 iterations to 134 for the chosen smooth field and constant forcing. These figures are not claims of universal speedup or conditioning guarantees.

## Verification

Ten unittest cases: SPD energy, independent operator comparison, heterogeneous direct-solve reference, second-order convergence, zero RHS, thread consistency, periodic residual replacement, input validation, non-convergence handling and Dirichlet boundary behavior. CI builds from source and runs tests plus the benchmark entry point on Linux. Hosted CI status is not yet verified. No GPU implementation, GPU measurements, distributed-memory scalability, or production concurrency claim is made.

## References

* Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM, 2003; conjugate gradients and preconditioning.
* R. J. LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations*, SIAM, 2007; elliptic finite differences and convergence.
* OpenMP Architecture Review Board, [OpenMP specifications](https://www.openmp.org/specifications/).
* SciPy, [conjugate-gradient solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.cg.html).

## Limitations and roadmap

Regular grids and scalar positive conductivity only. No adaptive mesh, multigrid, mixed boundary conditions, discontinuous-coefficient validation, anisotropy or native GPU backend. CSR is a compiled baseline, not a pure-Python straw man. Matrix-free avoids explicit CSR index/value storage but still holds face weights and work vectors. Further work: cache-blocking/stencil fusion, multigrid preconditioning, roofline profiling, OpenMP target/portable accelerator implementation validated on actual hardware, and strong scaling on a dedicated multicore system. No claims of scientific novelty are made.

MIT license.
