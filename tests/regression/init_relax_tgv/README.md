# Iterative initialization on a Taylor-Green vortex (2-D)

Checks `init.strategy = relax` (the Mei-style fixed-velocity initialization, see the
README section "Initial conditions and iterative initialization") against the one-shot
equilibrium start on the 2-D Taylor-Green vortex of [`../tgv2d/`](../tgv2d/).

`InitData.cpp` (this directory) prescribes the exact t=0 **velocity only** and leaves
`rho = 1`. The exact solution (`../tgv2d/TgvAnalytic.H`) also carries the pressure field
`rho = 1 - u0^2/(4 cs^2) (cos 2kx + cos 2ky)`, so a start from `feq(rho = 1, u)` begins with a
density that is inconsistent with the velocity and radiates acoustic waves. `main.cpp` runs
the case twice in one process, `init.strategy = equilibrium` and `init.strategy = relax`
(ParmParse override), advances `test.nsteps` steps each and compares density and velocity
with the exact solution every `test.sample_int` steps, in lattice units.

## Build and run

2-D only (`D2Q9`, `inputs`).

```sh
# GNUMake (from this directory — DIM=2, no MPI)
make                           # -> test_init_relax_tgv2d.gnu.ex
./test_init_relax_tgv2d.gnu.ex inputs

# CMake (from repo root)
cmake -S . -B build2d -Dmuphfasa_DIM=2 -Dmuphfasa_BUILD_TESTS=ON
cmake --build build2d -j$(nproc) --target test_init_relax_tgv
ctest --test-dir build2d -R init_relax_tgv --output-on-failure
```

## What is checked (exit code != 0 on failure)

| check | meaning | measured | limit (`inputs`) |
|---|---|---|---|
| time / start step | `time() == 0`, `startStep() == 0` after `initialize()` for both strategies | | exact |
| mass | relative error of `sum rho` after `initialize()` | 2e-13 | `test.mass_tol` 1e-12 |
| initial velocity pinned | relaxed start reports the exact velocity at t=0 (periodic domain: the reset pass pins every cell) | 1e-16 | `test.u0_tol` 1e-12 |
| initial density | max abs density error, relax / equilibrium, at t=0 | 0.39 | `test.rho0_ratio` 0.6 |
| density over the window | same, peak over the window | 0.39 | `test.rho_peak_ratio` 0.6 |
| velocity over the window | max abs velocity error, relax / equilibrium, peak | 0.53 | `test.u_peak_ratio` 0.8 |

The relaxation converges (`init.tol = 1e-10`) in about 3500 pseudo-steps (no physical time passes).

### Why the density error does not vanish

The relaxed density is the pressure field consistent with the held velocity *on the lattice*.
It matches the exact incompressible pressure only up to relative O(Mach) corrections: the case
deliberately uses a large lattice Mach number (`u0_lat = 0.098`, Ma ~ 0.17, see `inputs`) so the
O(u0^2) inconsistency of the equilibrium start is clearly visible, and about 40% of that error
remains after relaxing. With a smaller amplitude (e.g. `units.Re=2.5`, a quarter of `u0`)
the ratio drops to about 0.17. The limits above are measured values plus margin, not a claim
of exactness. The remaining density error excites residual acoustic oscillations in both
runs; the relaxed run's are smaller.

## Related

[`../init_relax_pipe/`](../init_relax_pipe/) exercises the same initialization with forcing,
embedded-boundary walls and a 3-D lattice; `tests/unit/test_init_relax.cpp` covers the kernels.
