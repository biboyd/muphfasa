// InitData.cpp — Taylor-Green vortex start with the VELOCITY ONLY prescribed.
//
// Same field as tests/regression/tgv2d/InitData.cpp, but the density is left
// at the uniform rho = 1 instead of the analytic pressure field
//     rho = 1 - u0^2/(4 cs^2) (cos 2kx + cos 2ky).
// A start from feq(rho = 1, u) therefore carries a density that is inconsistent
// with the velocity and radiates acoustic waves; init.strategy = relax lets the
// density settle for the held velocity before the first physical step.
//
// Shadows the default src/Simulation/InitData.cpp (see tgv2d/InitData.cpp for
// how the override is picked up). u0 is read like in tgv2d: units.ref_velocity
// converted to lattice units.

#include "InitData.H"
#include "../tgv2d/TgvAnalytic.H"

#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include "IO/InputParser.H"
#include "LBM/Units.H"

namespace muphfasa {

void initData(amrex::MultiFab& rho, amrex::MultiFab& vel, const UnitConverter& units)
{
    InputParser params;
    const amrex::Real u0 = units.toLatticeVelocity(params.refVelocity());

    const amrex::Box domain = rho.boxArray().minimalBox();
    const int N = domain.length(0);
    const amrex::Real k = tgv::waveNumber(N);

    for (amrex::MFIter mfi(rho); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real> const& r = rho.array(mfi);
        amrex::Array4<amrex::Real> const& u = vel.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int kc) {
            const amrex::Real x = amrex::Real(i) + amrex::Real(0.5);
            const amrex::Real y = amrex::Real(j) + amrex::Real(0.5);
            amrex::Real ux, uy;
            tgv::exactUV(x, y, k, u0, amrex::Real(0.0), amrex::Real(0.0), ux, uy);
            r(i, j, kc, 0) = amrex::Real(1.0);
            u(i, j, kc, 0) = ux;
            u(i, j, kc, 1) = uy;
        });
    }
}

} // namespace muphfasa
