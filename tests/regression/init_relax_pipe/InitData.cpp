// InitData.cpp — analytic Poiseuille profile inside the EB pipe, rho = 1.
//
// The 3-D pipe of tests/regression/pipe_poiseuille: circular pipe of radius
// eb.radius along x through eb.center, driven by forcing.accel (along x). In
// index units (cell centre = index + 1/2, origin at geometry.prob_lo) the
// steady analytic profile is
//     u_x(r) = F/(4 nu) (R^2 - r^2),   F = toLatticeAcceleration(accel_x), nu = (tau - 1/2)/3,
// which this file prescribes (lattice units) at the fluid cells, 0 outside the
// pipe, with rho = 1. Shadows the default quiescent src/Simulation/InitData.cpp
// (see tgv2d/InitData.cpp for the override mechanism). The EB geometry itself
// comes from ../pipe_poiseuille/EBFunc.cpp.

#include "InitData.H"

#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include "IO/InputParser.H"
#include "LBM/Units.H"

#include <vector>

namespace muphfasa {

void initData(amrex::MultiFab& rho, amrex::MultiFab& vel, const UnitConverter& units)
{
#if (AMREX_SPACEDIM == 3)
    InputParser params;
    const auto ncells = params.ncells();
    const auto plo = params.geometryProbLo();
    const auto phi = params.geometryProbHi();
    const amrex::Real dx = (phi[0] - plo[0]) / amrex::Real(ncells[0]);

    amrex::Real radius = 0;
    std::vector<amrex::Real> c;
    {
        amrex::ParmParse pp("eb");
        pp.get("radius", radius);
        pp.getarr("center", c);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(c.size()) == AMREX_SPACEDIM,
        "InitData: eb.center needs AMREX_SPACEDIM entries");

    const amrex::Real R  = radius / dx;
    const amrex::Real cy = (c[1] - plo[1]) / dx;
    const amrex::Real cz = (c[2] - plo[2]) / dx;
    const amrex::Real F  = units.toLatticeAcceleration(params.forcingAccel()[0]);
    const amrex::Real nu = (units.relaxationTime() - amrex::Real(0.5)) / amrex::Real(3.0);
    const amrex::Real pref = F / (amrex::Real(4.0) * nu);

    for (amrex::MFIter mfi(rho); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real> const& r = rho.array(mfi);
        amrex::Array4<amrex::Real> const& u = vel.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            const amrex::Real dy = amrex::Real(j) + amrex::Real(0.5) - cy;
            const amrex::Real dz = amrex::Real(k) + amrex::Real(0.5) - cz;
            const amrex::Real r2 = dy * dy + dz * dz;
            r(i, j, k, 0) = amrex::Real(1.0);
            u(i, j, k, 0) = (r2 < R * R) ? pref * (R * R - r2) : amrex::Real(0.0);
            u(i, j, k, 1) = amrex::Real(0.0);
            u(i, j, k, 2) = amrex::Real(0.0);
        });
    }
#else
    amrex::ignore_unused(rho, vel, units);
    amrex::Abort("init_relax_pipe is a 3-D test; build with DIM=3");
#endif
}

} // namespace muphfasa
