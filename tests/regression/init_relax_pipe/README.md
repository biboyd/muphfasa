# Iterative initialization of a forced EB pipe (3-D)

Checks `init.strategy = relax` (see the README section "Initial conditions and iterative
initialization") on the geometry and forcing of [`../pipe_poiseuille/`](../pipe_poiseuille/): a
circular pipe along x with Bouzidi embedded-boundary walls, a uniform body force (Guo scheme)
and a periodic x direction (`D3Q19`; `lbm.lattice_type=D3Q27` also passes as is, `D3Q15` needs
`init.tol=3e-9`, see below).
This is the case that covers forcing, EB walls and a 3-D lattice together.

`InitData.cpp` prescribes the analytic steady profile `u(r) = F/(4 nu) (R^2 - r^2)` (lattice
units, `rho = 1`), the pipe geometry comes from `../pipe_poiseuille/EBFunc.cpp` (found through
VPATH in the GNUmakefile, passed explicitly by CMake). `main.cpp` runs `init.strategy =
equilibrium` and `init.strategy = relax` back to back (ParmParse override) and measures over
fluid nodes only (EB-solid nodes skipped).

## Build and run

3-D, needs embedded boundaries.

```sh
# GNUMake (from this directory; USE_EB=TRUE is set in the GNUmakefile)
make DIM=3                              # -> test_init_relax_pipe3d.gnu.ex
./test_init_relax_pipe3d.gnu.ex inputs3d

# CMake (from repo root)
cmake -S . -B build3d -Dmuphfasa_DIM=3 -Dmuphfasa_ENABLE_EB=ON -Dmuphfasa_BUILD_TESTS=ON
cmake --build build3d -j$(nproc) --target test_init_relax_pipe
ctest --test-dir build3d -R init_relax_pipe --output-on-failure
```

## What this shows, and what it does not

* The one-shot start reports a velocity that is **~1% of U_max off the target in the pipe core** at
  t=0 (streaming across the profile's curvature), even far from the wall. The relaxed start reports
  the target there to round-off, because the final velocity-reset pass pins every cell whose
  streaming sources are all fluid cells (more than a few cells from the wall).
* It is **not** closer to the *discrete* steady state. The Bouzidi wall treatment settles the
  near-wall cells ~1% of U_max away from the analytic parabola (the same ~1.0e-2 as `pipe_poiseuille`
  at 4500 steps) whichever start is used, and the relaxed run drifts to that state. The peak error
  against the analytic profile over the window is therefore about the same for both starts
  (ratio 0.93), and the test only guards it against getting worse. The case validates the forcing + EB
  + 3-D path of the initialization; it does not claim an accuracy gain.
* Bouzidi interpolation does not conserve mass exactly, so the held-velocity iteration has **no exact
  fixed point**: the mean density keeps creeping (D3Q19: down ~3e-7 per pseudo-step, D3Q15: up, D3Q27:
  exactly conserved) and drags the velocity with it by ~1e-10 per convergence check. The convergence
  test counts the change of the density *shape* (about its mean) and of the velocity, and the mean only
  when an inflow/outflow/pressure-outlet face pins the level, so the loop still converges, provided
  `init.tol` is above the creep: D3Q19 converges in 620 pseudo-steps at `init.tol = 1e-9` (the value in
  `inputs3d`); D3Q15, whose creep is faster (~1.4e-9 per check, mass change 3.4e-4), needs
  `init.tol=3e-9` (600 pseudo-steps); D3Q27 conserves mass and converges in 30 pseudo-steps. With the
  default `init.tol = 1e-10` D3Q19 and D3Q15 would hit `init.max_iter` and abort (`init.run_on_max = 0`);
  `init.run_on_max = 1` is the escape hatch. `eb.wall_model=halfway` conserves mass and converges as usual.

## What is checked (exit code != 0 on failure)

| check | measured (D3Q19) | limit (`inputs3d`) |
|---|---|---|
| `time() == 0`, `startStep() == 0` after `initialize()` | | exact |
| solid nodes carry `rho = u = 0` after the relaxation | 0 | exact |
| populations finite | | |
| fluid-mass change caused by the relaxation | 1.7e-4 | `test.mass_tol` 1e-3 |
| velocity reported at t=0 equals the target in the core (r < R - 3), relative to U_max | 2e-15 | `test.core_tol` 1e-12 |
| the one-shot start is *not* pinned there (so the previous line cannot pass vacuously) | 1.04e-2 | must exceed `test.eq_core_min` 1e-3 |
| relaxed run after `test.nsteps` steps: max error, L2 error, transverse velocity | 1.05e-2, 1.06e-2, 3.0e-4 | 3e-2, 3e-2, 1e-3 (as `pipe_poiseuille`) |
| peak profile error, relax / equilibrium | 0.93 | `test.err_peak_ratio` 1.25 (regression guard) |

The program also prints the fluid-mass change over the whole run for both strategies; it is the solver's
own Bouzidi creep and is informational.
