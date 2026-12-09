// main.cpp — Regression test: iterative (fixed-velocity) initialization on a
// 2-D Taylor-Green vortex.
//
// InitData.cpp prescribes the exact t=0 VELOCITY and leaves rho = 1. The
// analytic solution (../tgv2d/TgvAnalytic.H) also has a pressure field,
//     rho = 1 - u0^2/(4 cs^2) (cos 2kx + cos 2ky),
// so the equilibrium start (init.strategy = equilibrium) begins with a density
// that is inconsistent with the velocity and radiates acoustic waves, while
// init.strategy = relax holds the velocity and lets the density settle first.
//
// The same program runs both strategies back to back (ParmParse override of
// init.strategy), advances test.nsteps steps each and compares velocity and
// density against the exact solution every test.sample_int steps, in lattice
// units. It checks (exit code != 0 on failure):
//   - after initialize(): time() == 0, startStep() == 0, mass conserved
//   - the relaxed start's density error is a fraction of the equilibrium
//     start's: at t=0 (test.rho0_ratio) and as the peak over the window
//     (test.rho_peak_ratio). It is not zero: the held-velocity fixed point matches
//     the exact pressure field only up to O(Mach) relative errors (with this
//     test's Mach ~0.17 about 40% of the equilibrium start's error remains)
//   - the relaxed start's velocity error is smaller than the equilibrium
//     start's over the window (test.u_peak_ratio, a ratio of peaks)
//   - right after initialize() the reported velocity IS the exact one to
//     test.u0_tol: the doubly periodic domain has no wall cells, so the final
//     velocity-reset pass pins every cell
// Prints a machine-readable RESULT line per strategy.

#include "IO/InputParser.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"
#include "../tgv2d/TgvAnalytic.H"

#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace muphfasa;

namespace {

using Real = amrex::Real;

struct Sample {
    int  step;
    Real err_rho;   // max |rho - rho_exact|
    Real err_u;     // max |u - u_exact| (all components)
};

struct RunResult {
    std::vector<Sample> samples;
    Real mass_rel_err = 0;      // |sum rho - N^2| / N^2 right after initialize()
    bool time_zero = false;     // time() == 0 && startStep() == 0 right after initialize()
    Real peak_rho = 0, peak_u = 0;
};

Real maxAbsDiff(const amrex::MultiFab& a, const amrex::MultiFab& b)
{
    amrex::MultiFab d(a.boxArray(), a.DistributionMap(), a.nComp(), 0);
    amrex::MultiFab::Copy(d, a, 0, 0, a.nComp(), 0);
    amrex::MultiFab::Subtract(d, b, 0, 0, a.nComp(), 0);
    Real m = 0;
    for (int c = 0; c < d.nComp(); ++c) { m = std::max(m, d.norm0(c, 0)); }
    return m;
}

RunResult runStrategy(const std::string& strategy, int nsteps, int sample_int)
{
    {
        amrex::ParmParse pp("init");
        pp.add("strategy", strategy);
    }
    InputParser params;
    std::unique_ptr<ISimulation> sim = makeSimulation(params);
    amrex::Print() << "\n=== init.strategy = " << strategy << " ===\n";
    sim->initialize();

    const auto ncells = params.ncells();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ncells[0] == ncells[1],
        "test_init_relax_tgv: domain must be square (one vortex wavelength per side)");
    const int N = ncells[0];
    const Real k = tgv::waveNumber(N);
    const Real u0 = sim->units().toLatticeVelocity(params.refVelocity());
    const Real nu = (sim->units().relaxationTime() - Real(0.5)) * tgv::kCs2;

    RunResult res;
    res.time_zero = (sim->time() == Real(0)) && (sim->startStep() == 0);
    {
        // m_rho right after initialize() is the lattice density of the initial state
        const Real mass = sim->rho().sum(0);
        const Real n2 = Real(N) * Real(N);
        res.mass_rel_err = std::abs(mass - n2) / n2;
    }

    amrex::MultiFab a_rho(sim->rho().boxArray(), sim->rho().DistributionMap(), 1, 0);
    amrex::MultiFab a_vel(sim->vel().boxArray(), sim->vel().DistributionMap(), AMREX_SPACEDIM, 0);

    // Macroscopic fields in lattice units at lattice time t; updateMacroscopic caches
    // per step index, so each call uses a fresh, increasing one.
    auto measure = [&](int step) {
        sim->updateMacroscopic(step, /*phys=*/false);
        tgv::calcAnalytic(a_rho, a_vel, k, u0, nu, sim->time());
        Sample s;
        s.step = step;
        s.err_rho = maxAbsDiff(sim->rho(), a_rho);
        s.err_u = maxAbsDiff(sim->vel(), a_vel);
        res.samples.push_back(s);
        res.peak_rho = std::max(res.peak_rho, s.err_rho);
        res.peak_u = std::max(res.peak_u, s.err_u);
        amrex::Print() << "  t=" << sim->time() << "  max|rho-rho_exact|=" << s.err_rho
                       << "  max|u-u_exact|=" << s.err_u << "\n";
    };

    measure(0);   // the initial state itself
    for (int step = 1; step <= nsteps; ++step) {
        sim->advance();
        if (step % sample_int == 0) { measure(step); }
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
        int nsteps = 300, sample_int = 10;
        Real rho0_ratio = Real(0.6), rho_peak_ratio = Real(0.6), u_peak_ratio = Real(0.8);
        Real mass_tol = Real(1e-12), u0_tol = Real(1e-12);
        {
            amrex::ParmParse pp("test");
            pp.query("nsteps", nsteps);
            pp.query("sample_int", sample_int);
            pp.query("rho0_ratio", rho0_ratio);
            pp.query("rho_peak_ratio", rho_peak_ratio);
            pp.query("u_peak_ratio", u_peak_ratio);
            pp.query("mass_tol", mass_tol);
            pp.query("u0_tol", u0_tol);
        }

        const RunResult eq = runStrategy("equilibrium", nsteps, sample_int);
        const RunResult rx = runStrategy("relax", nsteps, sample_int);

        const Real rho0_r = rx.samples.front().err_rho / eq.samples.front().err_rho;
        const Real rho_pk_r = rx.peak_rho / eq.peak_rho;
        const Real u_pk_r = rx.peak_u / eq.peak_u;

        amrex::Print() << "\n--- init_relax validation (TGV, velocity-only start) ---\n"
                       << "t=0 rho error:   equilibrium " << eq.samples.front().err_rho
                       << "  relax " << rx.samples.front().err_rho << "  ratio " << rho0_r << "\n"
                       << "peak rho error:  equilibrium " << eq.peak_rho << "  relax " << rx.peak_rho
                       << "  ratio " << rho_pk_r << "\n"
                       << "peak u error:    equilibrium " << eq.peak_u << "  relax " << rx.peak_u
                       << "  ratio " << u_pk_r << "\n"
                       << "RESULT rho0_ratio=" << rho0_r << " rho_peak_ratio=" << rho_pk_r
                       << " u_peak_ratio=" << u_pk_r
                       << " mass_eq=" << eq.mass_rel_err << " mass_relax=" << rx.mass_rel_err << "\n";

        bool ok = true;
        ok &= report("time/start step untouched", eq.time_zero && rx.time_zero,
                     "time() == 0 and startStep() == 0 after initialize() for both strategies");
        ok &= report("mass conserved", eq.mass_rel_err < mass_tol && rx.mass_rel_err < mass_tol,
                     fmt("relative mass error eq %.2e relax %.2e (tol %.1e)", eq.mass_rel_err, rx.mass_rel_err, mass_tol));
        ok &= report("initial velocity pinned", rx.samples.front().err_u < u0_tol,
                     fmt("relax max|u - u_exact| at t=0 = %.3e (tol %.1e)", rx.samples.front().err_u, u0_tol));
        ok &= report("initial density", rho0_r < rho0_ratio,
                     fmt("relax/equilibrium max|rho-rho_exact| at t=0 = %.3e (limit %.2e)", rho0_r, rho0_ratio));
        ok &= report("density over the window", rho_pk_r < rho_peak_ratio,
                     fmt("relax/equilibrium peak max|rho-rho_exact| = %.3e (limit %.2e)", rho_pk_r, rho_peak_ratio));
        ok &= report("velocity over the window", u_pk_r < u_peak_ratio,
                     fmt("relax/equilibrium peak max|u-u_exact| = %.3e (limit %.2e)", u_pk_r, u_peak_ratio));
        amrex::Print() << (ok ? "init_relax PASSED\n" : "init_relax FAILED\n");
        status = ok ? 0 : 1;
    }
    amrex::Finalize();
    return status;
}
