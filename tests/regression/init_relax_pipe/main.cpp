// main.cpp — Regression test: iterative (fixed-velocity) initialization of
// body-force-driven Poiseuille flow in a 3-D circular pipe with EMBEDDED-BOUNDARY
// walls (Guo forcing + Bouzidi cut-cell walls + 3-D lattice + periodic x).
//
// Geometry, forcing and analytic profile are those of tests/regression/pipe_poiseuille
//     u(r) = F/(4 nu) (R^2 - r^2),   U_max = F R^2 / (4 nu)     (lattice units)
// and InitData.cpp prescribes that profile (rho = 1) as the initial velocity. The
// program runs init.strategy = equilibrium (one-shot feq of the profile) and
// init.strategy = relax (fixed-velocity pseudo-steps + velocity reset) back to
// back, advances test.nsteps steps each, and measures over FLUID nodes only
// (EB-solid nodes skipped) against the analytic profile every test.sample_int steps.
//
// What this does and does not show. The relaxation holds the analytic profile fixed, so
// the relaxed start is consistent with it (pressure, non-equilibrium part, wall coupling)
// and reports it exactly away from the walls. It is NOT closer to the DISCRETE steady
// state than the one-shot start: the Bouzidi wall treatment settles the near-wall cells
// ~1% away from the analytic parabola whichever start is used, and the relaxed run drifts
// to that same state. The checks below therefore validate the forcing + EB + 3-D path,
// not a gain in accuracy.
//
// Checks (exit code != 0 on failure):
//   structure   time() == 0 and startStep() == 0 after initialize(); solid nodes carry
//               rho = u = 0 after the relaxation; the relaxed state is finite; the
//               relaxation converged (it aborts otherwise)
//   mass        the relaxation changes the fluid mass by less than test.mass_tol (Bouzidi
//               walls are not mass-conservative, so the mean density creeps a little)
//   pinned core the velocity reported right after initialize() equals the analytic target
//               at cells further than 3 cells from the wall (all streaming sources are
//               fluid cells there) to test.core_tol, relative to U_max. The one-shot start
//               does not: streaming across the profile's curvature shifts it by ~1% of U_max
//               (test.eq_core_min asserts that this problem is really there, so the check
//               cannot pass vacuously)
//   accuracy    after test.nsteps steps the relaxed run is within the pipe_poiseuille
//               accuracy bands (test.max_rel_err / l2_rel_err / max_transverse) and its peak
//               profile error is not worse than the equilibrium start's by more than
//               test.err_peak_ratio (a regression guard, not a benefit claim)
// Prints a machine-readable RESULT line.

#include <AMReX.H>
#include <AMReX_EB2.H>
#include <AMReX_EBCellFlag.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParReduce.H>
#include <AMReX_Print.H>
#include <AMReX_Tuple.H>
#include <AMReX_TypeList.H>

#include "Geometry/EBClassify.H"
#include "IO/InputParser.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace muphfasa;

namespace {

using Real = amrex::Real;

// Analytic steady profile in index space.
struct Analytic {
    Real F = 0, nu = 0, umax = 0;
    Real R = 0, cy = 0, cz = 0;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real operator()(int /*i*/, int j, int k) const noexcept {
        const Real dy = Real(j) + Real(0.5) - cy;
        const Real dz = Real(k) + Real(0.5) - cz;
        return F / (Real(4) * nu) * (R * R - (dy * dy + dz * dz));
    }
};

struct Stats {
    Real max_err = 0;    // max |u_x - u_a| over fluid nodes
    Real l2_err = 0;     // sqrt(sum (u_x-u_a)^2 / sum u_a^2) over fluid nodes
    Real max_trans = 0;  // max |u_transverse| over fluid nodes
    Real mean_u = 0;     // mean u_x over fluid nodes
};

// Statistics over the valid cells that are not EB-solid. vel is in lattice units.
Stats measure(const amrex::MultiFab& vel, const amrex::EBFArrayBoxFactory& factory, const Analytic& an)
{
    const auto& type = factory.getMultiEBCellFlagFab();
    const auto& volfrac = factory.getVolFrac();

    using namespace amrex;
    const auto vel_arrs  = vel.const_arrays();
    const auto type_arrs = type.const_arrays();
    const auto vfrac_arrs = volfrac.const_arrays();

    const auto r = ParReduce(
        TypeList<ReduceOpMax, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpMax, ReduceOpSum>{},
        TypeList<Real, Real, Real, Real, Real, Real>{}, vel, IntVect(0),
        [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept
            -> GpuTuple<Real, Real, Real, Real, Real, Real> {
            if (type_arrs[b](i, j, k).isCovered() || ebIsSolid(vfrac_arrs[b](i, j, k))) {
                return {Real(0), Real(0), Real(0), Real(0), Real(0), Real(0)};
            }
            const Real ux = vel_arrs[b](i, j, k, 0);
            const Real ua = an(i, j, k);
            Real trans = Real(0);
            for (int c = 1; c < AMREX_SPACEDIM; ++c) {
                trans = amrex::max(trans, amrex::Math::abs(vel_arrs[b](i, j, k, c)));
            }
            return {amrex::Math::abs(ux - ua), (ux - ua) * (ux - ua), ua * ua, ux, trans, Real(1)};
        });
    Real max_err = get<0>(r), s_e2 = get<1>(r), s_a2 = get<2>(r), s_ux = get<3>(r);
    Real max_trans = get<4>(r), count = get<5>(r);
    ParallelDescriptor::ReduceRealMax(max_err);
    ParallelDescriptor::ReduceRealMax(max_trans);
    ParallelDescriptor::ReduceRealSum(s_e2);
    ParallelDescriptor::ReduceRealSum(s_a2);
    ParallelDescriptor::ReduceRealSum(s_ux);
    ParallelDescriptor::ReduceRealSum(count);
    Stats st;
    st.max_err   = max_err;
    st.l2_err    = (s_a2 > Real(0)) ? std::sqrt(s_e2 / s_a2) : Real(0);
    st.max_trans = max_trans;
    st.mean_u    = (count > Real(0)) ? s_ux / count : Real(0);
    return st;
}

// max |u_x - u_a| over the cells further than `margin` cells (index units) inside the wall
// (r < R - margin), relative to nothing: caller divides by U_max. Lattice-unit velocity.
Real coreDeviation(const amrex::MultiFab& vel, const Analytic& an, Real margin)
{
    using namespace amrex;
    const auto vel_arrs = vel.const_arrays();
    const Real rmax = an.R - margin;
    Real m = ParReduce(TypeList<ReduceOpMax>{}, TypeList<Real>{}, vel, IntVect(0),
        [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> GpuTuple<Real> {
            const Real dy = Real(j) + Real(0.5) - an.cy;
            const Real dz = Real(k) + Real(0.5) - an.cz;
            if (dy * dy + dz * dz >= rmax * rmax) { return {Real(0)}; }
            return {amrex::Math::abs(vel_arrs[b](i, j, k, 0) - an(i, j, k))};
        });
    ParallelDescriptor::ReduceRealMax(m);
    return m;
}

// Fluid mass and the largest |rho|, |u| found on solid nodes (must be 0), from the
// lattice-unit macroscopic fields of the simulation.
struct MassInfo { Real fluid_mass = 0; Real solid_dirt = 0; Real nfluid = 0; };

MassInfo massInfo(const ISimulation& sim)
{
    const auto& factory = sim.EBFactory();
    const auto& type = factory.getMultiEBCellFlagFab();
    const auto& volfrac = factory.getVolFrac();
    using namespace amrex;
    const auto rho_arrs = sim.rho().const_arrays();
    const auto vel_arrs = sim.vel().const_arrays();
    const auto type_arrs = type.const_arrays();
    const auto vfrac_arrs = volfrac.const_arrays();
    const auto r = ParReduce(
        TypeList<ReduceOpSum, ReduceOpMax, ReduceOpSum>{}, TypeList<Real, Real, Real>{},
        sim.rho(), IntVect(0),
        [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> GpuTuple<Real, Real, Real> {
            const bool solid = type_arrs[b](i, j, k).isCovered() || ebIsSolid(vfrac_arrs[b](i, j, k));
            if (!solid) { return {rho_arrs[b](i, j, k, 0), Real(0), Real(1)}; }
            Real dirt = amrex::Math::abs(rho_arrs[b](i, j, k, 0));
            for (int c = 0; c < AMREX_SPACEDIM; ++c) {
                dirt = amrex::max(dirt, amrex::Math::abs(vel_arrs[b](i, j, k, c)));
            }
            return {Real(0), dirt, Real(0)};
        });
    MassInfo m;
    m.fluid_mass = get<0>(r);
    m.solid_dirt = get<1>(r);
    m.nfluid = get<2>(r);
    ParallelDescriptor::ReduceRealSum(m.fluid_mass);
    ParallelDescriptor::ReduceRealMax(m.solid_dirt);
    ParallelDescriptor::ReduceRealSum(m.nfluid);
    return m;
}

struct Sample { int step; Stats st; };

struct RunResult {
    std::vector<Sample> samples;
    bool time_zero = false;
    MassInfo mass0;
    bool finite = true;
    Real peak_err = 0;         // peak of max_err/U_max over the window
    Real peak_trans = 0;       // peak of max_trans/U_max over the window
    Real core_dev0 = 0;        // max |u(t=0) - u_target| / U_max in the core (r < R - 3), after updateMacroscopic(0)
    Real mass_change = 0;      // relative fluid-mass change between the seed and the state after initialize()
    Real mass_change_end = 0;  // same, at the end of the run (informational: Bouzidi creep of the solver itself)
    Stats final_stats;
};

// Pops the EB2 index space the simulation pushed when it goes out of scope; declared
// before the simulation so the simulation (and its EB factory) dies first.
struct PopGuard {
    bool armed = false;
    ~PopGuard() { if (armed) { amrex::EB2::IndexSpace::pop(); } }
};

// `an` carries the geometry (index units); F, nu and U_max are filled in here from the
// simulation's own lattice scales.
RunResult runStrategy(const std::string& strategy, int nsteps, int sample_int, Analytic& an)
{
    {
        amrex::ParmParse pp("init");
        pp.add("strategy", strategy);
    }
    InputParser params;
    PopGuard pop;
    std::unique_ptr<ISimulation> sim = makeSimulation(params);
    pop.armed = true;
    amrex::Print() << "\n=== init.strategy = " << strategy << " ===\n";
    sim->initialize();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sim->hasEB(),
        "test_init_relax_pipe: needs geometry.use_eb = 1 and an EB build (USE_EB=TRUE / muphfasa_ENABLE_EB=ON)");

    an.nu = (sim->units().relaxationTime() - Real(0.5)) / Real(3.0);
    an.F = sim->units().toLatticeAcceleration(params.forcingAccel()[0]);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(an.F != Real(0), "test_init_relax_pipe: forcing.accel x-component must be nonzero");
    an.umax = an.F * an.R * an.R / (Real(4) * an.nu);
    amrex::Print() << "3-D EB pipe: R = " << an.R << " cells, axis at (y,z) = (" << an.cy << ", " << an.cz
                   << "), nu_lat=" << an.nu << " F_lat=" << an.F << " predicted U_max=" << an.umax << "\n";
    RunResult res;
    res.time_zero = (sim->time() == Real(0)) && (sim->startStep() == 0);

    // state right after initialize(): lattice-unit macros (m_rho / m_vel as left by init)
    res.mass0 = massInfo(*sim);
    res.mass_change = (res.mass0.nfluid > Real(0)) ? std::abs(res.mass0.fluid_mass - res.mass0.nfluid) / res.mass0.nfluid
                                                   : Real(0);
    for (int comp = 0; comp < sim->f().nComp(); ++comp) {
        res.finite = res.finite && std::isfinite(sim->f().norm0(comp, 0));
    }

    const auto& factory = sim->EBFactory();
    auto sample = [&](int step) {
        sim->updateMacroscopic(step, /*phys=*/false);   // lattice units
        const Stats st = measure(sim->vel(), factory, an);
        if (res.samples.empty()) { res.core_dev0 = coreDeviation(sim->vel(), an, Real(3)) / an.umax; }
        res.samples.push_back({step, st});
        res.peak_err = std::max(res.peak_err, st.max_err / an.umax);
        res.peak_trans = std::max(res.peak_trans, st.max_trans / an.umax);
        amrex::Print() << "  step " << step << ": max_err/U_max=" << st.max_err / an.umax
                       << " l2=" << st.l2_err << " trans/U_max=" << st.max_trans / an.umax
                       << " mean_u/U_max=" << st.mean_u / an.umax << "\n";
        res.final_stats = st;
        const MassInfo mi = massInfo(*sim);
        res.mass_change_end = (mi.nfluid > Real(0)) ? (mi.fluid_mass - mi.nfluid) / mi.nfluid : Real(0);
    };

    sample(0);
    for (int step = 1; step <= nsteps; ++step) {
        sim->advance();
        if (step % sample_int == 0 || step == nsteps) { sample(step); }
    }
    return res;
}

bool report(const char* name, bool ok, const std::string& detail)
{
    amrex::Print() << (ok ? "PASS  " : "FAIL  ") << name << ": " << detail << "\n";
    return ok;
}

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0)
{
    char buf[400];
    std::snprintf(buf, sizeof(buf), f, a, b, c);
    return buf;
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    int status = 0;
    {
        InputParser params0;
        Analytic an;
        {
            // geometry in index units, forcing and viscosity from the lattice scales
            const auto ncells = params0.ncells();
            const auto plo = params0.geometryProbLo();
            const auto phi = params0.geometryProbHi();
            const Real dx = (phi[0] - plo[0]) / Real(ncells[0]);
            Real radius = 0;
            std::vector<Real> center;
            amrex::ParmParse pp("eb");
            pp.get("radius", radius);
            pp.getarr("center", center);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(AMREX_SPACEDIM == 3 && static_cast<int>(center.size()) == AMREX_SPACEDIM,
                "test_init_relax_pipe: a 3-D build and eb.center with 3 entries are required");
            an.R  = radius / dx;
            an.cy = (center[1] - plo[1]) / dx;
            an.cz = (center[2] - plo[2]) / dx;
        }
        int nsteps = 300, sample_int = 10;
        Real mass_tol = Real(1e-3), core_tol = Real(1e-12), eq_core_min = Real(1e-3);
        Real max_rel_err = Real(3.0e-2), l2_rel_err = Real(3.0e-2), max_transverse = Real(1.0e-3);
        Real err_peak_ratio = Real(1.25);
        {
            amrex::ParmParse pp("test");
            pp.query("nsteps", nsteps);
            pp.query("sample_int", sample_int);
            pp.query("mass_tol", mass_tol);
            pp.query("core_tol", core_tol);
            pp.query("eq_core_min", eq_core_min);
            pp.query("max_rel_err", max_rel_err);
            pp.query("l2_rel_err", l2_rel_err);
            pp.query("max_transverse", max_transverse);
            pp.query("err_peak_ratio", err_peak_ratio);
        }

        const RunResult eq = runStrategy("equilibrium", nsteps, sample_int, an);
        const RunResult rx = runStrategy("relax", nsteps, sample_int, an);

        const Real err_r = rx.peak_err / eq.peak_err;
        amrex::Print() << "\n--- init_relax_pipe validation (3D EB pipe, forced) ---\n"
                       << "max|u-u_a|/U_max at t=0 (after one stream): equilibrium " << eq.samples.front().st.max_err / an.umax
                       << "  relax " << rx.samples.front().st.max_err / an.umax << "\n"
                       << "peak max|u-u_a|/U_max over the window:      equilibrium " << eq.peak_err << "  relax " << rx.peak_err
                       << "  ratio " << err_r << "\n"
                       << "peak transverse/U_max:                      equilibrium " << eq.peak_trans << "  relax " << rx.peak_trans << "\n"
                       << "core (r < R-3) |u(t=0) - target|/U_max:     equilibrium " << eq.core_dev0 << "  relax " << rx.core_dev0 << "\n"
                       << "fluid-mass change at initialize():          equilibrium " << eq.mass_change << "  relax " << rx.mass_change << "\n"
                       << "fluid-mass change at the end of the run:    equilibrium " << eq.mass_change_end << "  relax " << rx.mass_change_end << "\n"
                       << "RESULT err_peak_ratio=" << err_r << " core_dev0_relax=" << rx.core_dev0
                       << " mass_change_relax=" << rx.mass_change
                       << " final_max_rel=" << rx.final_stats.max_err / an.umax
                       << " final_l2=" << rx.final_stats.l2_err
                       << " final_trans=" << rx.final_stats.max_trans / an.umax << "\n";

        bool ok = true;
        ok &= report("time/start step untouched", eq.time_zero && rx.time_zero,
                     "time() == 0 and startStep() == 0 after initialize() for both strategies");
        // (the equilibrium start leaves the seed values in solid nodes until the first updateMacroscopic)
        ok &= report("solid nodes empty", rx.mass0.solid_dirt == Real(0),
                     fmt("max |rho|,|u| on solid nodes after the relaxation: %.1e", rx.mass0.solid_dirt));
        ok &= report("finite", rx.finite && eq.finite, "all populations finite after initialize()");
        ok &= report("fluid mass", rx.mass_change < mass_tol,
                     fmt("relative fluid-mass change from the relaxation = %.3e (tol %.1e)", rx.mass_change, mass_tol));
        ok &= report("pinned core", rx.core_dev0 < core_tol,
                     fmt("core max |u(t=0) - u_target|/U_max = %.3e (tol %.1e)", rx.core_dev0, core_tol));
        ok &= report("equilibrium start is not pinned", eq.core_dev0 > eq_core_min,
                     fmt("equilibrium core max |u(t=0) - u_target|/U_max = %.3e (must exceed %.1e)", eq.core_dev0, eq_core_min));
        const Real fin_rel = rx.final_stats.max_err / an.umax;
        const Real fin_trans = rx.final_stats.max_trans / an.umax;
        ok &= report("relaxed run: profile max error", fin_rel < max_rel_err,
                     fmt("max |u_x-u_a|/U_max = %.3e (tol %.1e)", fin_rel, max_rel_err));
        ok &= report("relaxed run: profile L2 error", rx.final_stats.l2_err < l2_rel_err,
                     fmt("L2 rel error = %.3e (tol %.1e)", rx.final_stats.l2_err, l2_rel_err));
        ok &= report("relaxed run: transverse velocity", fin_trans < max_transverse,
                     fmt("max |u_trans|/U_max = %.3e (tol %.1e)", fin_trans, max_transverse));
        ok &= report("peak profile error vs equilibrium start", err_r <= err_peak_ratio,
                     fmt("relax/equilibrium peak max|u-u_a|/U_max = %.3f (limit %.2f)", err_r, err_peak_ratio));
        amrex::Print() << (ok ? "init_relax_pipe PASSED\n" : "init_relax_pipe FAILED\n");
        status = ok ? 0 : 1;
    }
    amrex::Finalize();
    return status;
}
