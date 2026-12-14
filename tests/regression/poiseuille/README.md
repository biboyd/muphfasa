# Poiseuille flow regression test

Plane Poiseuille flow driven by a uniform body force (Guo forcing, `forcing.accel`):
periodic in x (and y in 3D), `NoSlip` walls at y=lo/hi (2D) or z=lo/hi (3D). With
H = wall-normal cell count (halfway bounce-back, as in the Couette test) and lattice
force F, the steady state is

    u(y) = F/(2 nu) * y * (H - y)           (y = j + 1/2 at cell centres)
    U_max = F H^2 / (8 nu),  U_mean = F H^2 / (12 nu) = (2/3) U_max

`main.cpp` prints the predicted `U_max`/`U_mean`/Mach number, writes
`pltXXXXXXX`/`analytic_pltXXXXXXX` pairs for `fcompare`, and at the end asserts
(exit code 1 on failure) that the profile error, mean-velocity error (both relative to
`U_max`, tolerance `test.max_rel_err`, default 1e-2), transverse velocity and density
spread are small. `sim.max_step` must be long enough to reach steady state
(2.5 H^2/nu_lat in the shipped inputs).

The mean-velocity check compares against the cell-centre mean of the exact profile,
`(2/3) U_max + U_max/(3H^2)`, i.e. what an exact discrete solution has (in the inflow
variant below, `Uin` fixes the mean to `(2/3) U_max` itself).

## TRT / MRT variants
With the TRT or MRT collision model and magic parameter 3/16, halfway bounce-back walls sit
exactly midway between cell centres, so the steady solution reproduces the parabola to
round-off (observed ~2e-11 relative to `U_max`; BGK's slip error at tau = 0.8 is 5e-4).
CMake registers `regression_poiseuille_trt` and `regression_poiseuille_mrt`, which run
`inputs` (`inputs3d` in 3D) with `lbm.collision_model=TRT|MRT lbm.magic_param=0.1875
test.max_rel_err=1e-8`.

## Inflow / PressureOutlet variant
`inputs_inflow` (2D) and `inputs3d_inflow` (3D, D3Q19) drive the same flow through a
uniform `Inflow` at x=lo and a fixed-density `PressureOutlet` at x=hi (density from
`bc.hix_rho`, default `units.ref_density`) together with the body force. The zero-gradient
`Outflow` cannot be used here: with `NoSlip` walls it has no density anchor and the mean
density drifts. The inlet is uniform, so the profile develops downstream and only
`test.window` (fractions of the length) is compared with the parabola. Where `NoSlip`
outranks `Inflow` at the inlet/wall corners the diagonal populations lose their inflow
correction, so the delivered flux is `Uin (1 - 1/(3H))`; the inputs set
`Uin = U_mean 3H/(3H-1)` and the test asserts this.

## Iterative-initialization variant
`inputs_relax` (2D) and `inputs3d_relax` (3D) include `inputs` / `inputs3d` (ParmParse
`FILE =`) and only set `init.strategy = relax`: the run starts from the iterative
fixed-velocity initialization instead of `f = feq(rho, u)` and must pass the same final
checks. The target is the default quiescent `initData()`, so the relaxation converges in about
30 pseudo-steps; the final profile error is 5.08e-4 of U_max, as for the plain inputs. This is a
consistency check of the relax path with forcing and walls; the accuracy-oriented checks of the
initialization are `tests/regression/init_relax_tgv` and `tests/regression/init_relax_pipe`.

## Build and run
```sh
# GNUMake (from this directory — defaults to DIM=2, no MPI)
make DIM=2                  # -> test_poiseuille2d.gnu.ex
./test_poiseuille2d.gnu.ex inputs
./test_poiseuille2d.gnu.ex inputs_inflow   # Inflow / PressureOutlet
./test_poiseuille2d.gnu.ex inputs_relax    # started with init.strategy = relax
make DIM=3                  # -> test_poiseuille3d.gnu.ex
./test_poiseuille3d.gnu.ex inputs3d      # lbm.lattice_type=D3Q15/D3Q27 for the others
./test_poiseuille3d.gnu.ex inputs3d_inflow
./test_poiseuille3d.gnu.ex inputs3d_relax

# CMake (from repo root)
cmake -S . -B build2d -Dmuphfasa_DIM=2 -Dmuphfasa_BUILD_TESTS=ON
cmake --build build2d -j$(nproc) --target test_poiseuille
build2d/tests/test_poiseuille tests/regression/poiseuille/inputs
ctest --test-dir build2d -R poiseuille --output-on-failure

# 3-D CMake
cmake -S . -B build -Dmuphfasa_DIM=3 -Dmuphfasa_BUILD_TESTS=ON
cmake --build build -j$(nproc) --target test_poiseuille
build/tests/test_poiseuille tests/regression/poiseuille/inputs3d
```

## Convergence study
```sh
python3 convergence.py                   # 2-D, N = 16 32 64, writes poiseuille2d_convergence.csv/.png
python3 convergence.py --dim 3 --min-order 1.8
```
The physical problem is fixed and `lbm.tau` pinned, so `nu_lat` is constant and
`F_lat` scales like dx^3. Expected observed order ~2.

## Magic relaxation time
At `Lambda = (tau - 1/2)^2 = 3/16` (`lbm.tau=0.9330127`) BGK + halfway bounce-back is
expected to reproduce the parabola essentially to round-off; run with that override as
a diagnostic of the force term and wall treatment.
