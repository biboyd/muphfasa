// test_init_relax.cpp — Unit tests for the iterative fixed-velocity
// initialization (init.strategy = relax; src/LBM/Initialization.{H,cpp}, driven by
// relaxFixedVelocity() through SimulationImpl::relaxInitialConditions()).
//
// Kernel level (host, hand-built MultiFabs, every lattice of the active DIM):
//   - pullCollideFixedVelocityMF == hand-written reference
//       f* = (1-w) f_pulled + w feq(rho, u_target) [+ Guo term(u_target)],
//     and the moment identity  sum c f* = (1-w) sum c f + w rho u_t + (1-w/2) F
//     (pins "no F/(2 rho) shift in the collide": feq carries the hydrodynamic u)
//   - with u_target set to the streamed hydrodynamic velocity it reduces to the
//     ordinary pullCollideFusedMF; f = feq(rho, u_t) is a fixed point (no force)
//   - computeVelocityResetDelta: delta sums to 0, f_p + delta keeps sum f and has the
//     target hydrodynamic velocity (no force and Guo), idempotent, zero on
//     feq(rho, u_t); applyVelocityResetDelta pushes delta(y + c_n, n) onto f(y, n)
//   - parseInitStrategy and the pure loop decision relaxOutcome
// Simulation level (ISimulation, back-to-back runs through ParmParse):
//   - uniform periodic box: relaxation leaves f = feq(1,0); time/start step untouched
//   - uniform forced box: final_reset pins u to the target; without it the fixed
//     point reports u_target + F/(omega rho)
//   - lid-driven box: mass conserved, layout independent, differs from the
//     equilibrium seed, the macroscopic-update cache is left alone
//   - PressureOutlet box: the mean density keeps counting until it reaches the outlet value
//   - max_iter / run_on_max semantics, input validation, restart ignores init.*
//   - EB (built with EB): solid nodes stay empty, fluid mass conserved
// amrex::Abort is turned into an exception (amrex.throw_exception) so the abort
// paths can be exercised in-process.

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Array.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FileSystem.H>
#include <AMReX_Loop.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#ifdef AMREX_USE_EB
#include <AMReX_EB2.H>
#include <AMReX_EBFabFactory.H>
#include "Geometry/EBClassify.H"
#endif

#include "IO/Checkpoint.H"
#include "IO/InputParser.H"
#include "LBM/Collision.H"
#include "LBM/Equilibrium.H"
#include "LBM/Initialization.H"
#include "LBM/LatticeDescriptor.H"
#include "LBM/Macroscopic.H"
#include "LBM/Streaming.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace muphfasa;

namespace {

using Real = amrex::Real;
using Vec  = amrex::GpuArray<Real, AMREX_SPACEDIM>;

int g_failures = 0;

void check(bool ok, const std::string& where, const std::string& what, double err = 0.0)
{
    if (!ok) {
        ++g_failures;
        amrex::Print() << "  FAIL [" << where << "] " << what << " (value=" << err << ")\n";
    }
}

void checkLE(double v, double tol, const std::string& where, const std::string& what)
{
    check(std::isfinite(v) && v <= tol, where, what + " <= " + std::to_string(tol), v);
}

template <typename LT>
Real cComp(int n, int d)
{
    if (d == 0) { return LT::cx(n); }
    if (d == 1) { return LT::cy(n); }
#if (AMREX_SPACEDIM == 3)
    return LT::cz(n);
#else
    return 0;
#endif
}

template <typename LT>
Real feqCell(Real rho, Vec const& u, int n)
{
#if (AMREX_SPACEDIM == 2)
    return computeEquilibriumCell2D<LT>(rho, u, n);
#else
    return computeEquilibriumCell3D<LT>(rho, u, n);
#endif
}

// ════════════════════════════════════════════════════════════════════════════
// Kernel level
// ════════════════════════════════════════════════════════════════════════════

// Host-side reference of one fixed-velocity pseudo-step for one cell: pull from
// fin by hand, moments by hand, BGK + (optionally) the Guo term.
template <typename LT>
void referenceCell(amrex::Array4<const Real> const& fin, int i, int j, int k,
                   Vec const& ut, Real omega, bool forced, Vec const& F,
                   Real* fstar, Real& rho_ref, Vec& uact_ref,
                   Real* mom_in, Real* mom_out)
{
    constexpr int D = AMREX_SPACEDIM;
    Real f[LT::Q];
    for (int n = 0; n < LT::Q; ++n) {
        const int ii = i - int(cComp<LT>(n, 0));
        const int jj = j - int(cComp<LT>(n, 1));
        const int kk = (D == 3) ? k - int(cComp<LT>(n, 2)) : k;
        f[n] = fin(ii, jj, kk, n);
    }
    rho_ref = 0;
    for (int n = 0; n < LT::Q; ++n) { rho_ref += f[n]; }
    for (int d = 0; d < D; ++d) {
        Real m = 0;
        for (int n = 0; n < LT::Q; ++n) { m += cComp<LT>(n, d) * f[n]; }
        mom_in[d] = m;
        uact_ref[d] = (m + (forced ? Real(0.5) * F[d] : Real(0))) / rho_ref;
    }
    for (int d = 0; d < D; ++d) { mom_out[d] = 0; }
    for (int n = 0; n < LT::Q; ++n) {
        Real v = (Real(1) - omega) * f[n] + omega * feqCell<LT>(rho_ref, ut, n);
        if (forced) { v += GuoForce{F}.template term<LT>(n, ut, omega); }
        fstar[n] = v;
        for (int d = 0; d < D; ++d) { mom_out[d] += cComp<LT>(n, d) * v; }
    }
}

template <typename LT>
void testKernels(const char* name, std::mt19937& rng)
{
    amrex::Print() << "  " << name << " (kernels)\n";
    constexpr int D = AMREX_SPACEDIM;
    constexpr int Q = LT::Q;
    std::uniform_real_distribution<double> uni(-1.0, 1.0);

    // 2^D boxes of 2^D cells; fin carries random data in its ghost layer too
    // (no FillBoundary), which the pull reads.
    amrex::BoxArray ba(amrex::Box(amrex::IntVect(0), amrex::IntVect(3)));
    ba.maxSize(2);
    amrex::DistributionMapping dm(ba);
    const amrex::MFInfo info = amrex::MFInfo().SetArena(amrex::The_Pinned_Arena());

    amrex::MultiFab fin(ba, dm, Q, 1, info);
    amrex::MultiFab ut(ba, dm, D, 0, info);
    for (amrex::MFIter mfi(fin); mfi.isValid(); ++mfi) {
        auto const& a = fin.array(mfi);
        amrex::LoopOnCpu(mfi.fabbox(), [&] (int i, int j, int k) {
            for (int n = 0; n < Q; ++n) { a(i, j, k, n) = LT::weights(n) * (1.0 + 0.1 * uni(rng)); }
        });
        auto const& u = ut.array(mfi);
        amrex::LoopOnCpu(ut[mfi].box(), [&] (int i, int j, int k) {   // ut has no ghost cells
            for (int d = 0; d < D; ++d) { u(i, j, k, d) = 0.05 * uni(rng); }
        });
    }

    Vec F{}, zero{};
    for (int d = 0; d < D; ++d) { F[d] = 1e-3 * (d + 1); zero[d] = 0; }

    for (double omega : {0.8, 1.0, 1.5}) {
        for (int forced = 0; forced < 2; ++forced) {
            amrex::MultiFab fout(ba, dm, Q, 0, info), rho_o(ba, dm, 1, 0, info), u_o(ba, dm, D, 0, info);
            fout.setVal(0); rho_o.setVal(0); u_o.setVal(0);
            if (forced) {
                pullCollideFixedVelocityMF<LT, BGK>(fin, fout, ut, rho_o, u_o, CollisionParams<LT, BGK>{omega}, GuoForce{F});
            } else {
                pullCollideFixedVelocityMF<LT, BGK>(fin, fout, ut, rho_o, u_o, CollisionParams<LT, BGK>{omega}, NoForce{});
            }

            double err_f = 0, err_rho = 0, err_u = 0, err_mom = 0;
            for (amrex::MFIter mfi(fin); mfi.isValid(); ++mfi) {
                auto const& fi = fin.const_array(mfi);
                auto const& uti = ut.const_array(mfi);
                auto const& fo = fout.const_array(mfi);
                auto const& ro = rho_o.const_array(mfi);
                auto const& uo = u_o.const_array(mfi);
                amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                    Vec u_t{};
                    for (int d = 0; d < D; ++d) { u_t[d] = uti(i, j, k, d); }
                    Real ref[Q], rho_ref = 0, mom_in[D], mom_out[D];
                    Vec uact_ref{};
                    referenceCell<LT>(fi, i, j, k, u_t, omega, forced != 0, F, ref, rho_ref, uact_ref, mom_in, mom_out);
                    for (int n = 0; n < Q; ++n) { err_f = std::max(err_f, std::abs(double(fo(i, j, k, n) - ref[n]))); }
                    err_rho = std::max(err_rho, std::abs(double(ro(i, j, k, 0) - rho_ref)));
                    for (int d = 0; d < D; ++d) {
                        err_u = std::max(err_u, std::abs(double(uo(i, j, k, d) - uact_ref[d])));
                        // sum c f* = (1-w) sum c f + w rho u_t + (1-w/2) F
                        const Real expect = (1 - omega) * mom_in[d] + omega * rho_ref * u_t[d]
                                          + (forced ? (1 - 0.5 * omega) * F[d] : Real(0));
                        err_mom = std::max(err_mom, std::abs(double(mom_out[d] - expect)));
                        // and the kernel's own output obeys it too
                        Real m = 0;
                        for (int n = 0; n < Q; ++n) { m += cComp<LT>(n, d) * fo(i, j, k, n); }
                        err_mom = std::max(err_mom, std::abs(double(m - expect)));
                    }
                });
            }
            const std::string tag = std::string(name) + (forced ? " Guo" : " NoForce") + " w=" + std::to_string(omega);
            checkLE(err_f, 1e-13, tag, "fixed-velocity collide matches the reference");
            checkLE(err_rho, 1e-13, tag, "scratch rho");
            checkLE(err_u, 1e-13, tag, "scratch streamed velocity");
            checkLE(err_mom, 1e-13, tag, "momentum identity sum c f* = (1-w)sum c f + w rho u_t + (1-w/2)F");

            // (guard against ignoring the target) differs from the ordinary collide
            amrex::MultiFab nat(ba, dm, Q, 0, info);
            if (forced) { pullCollideFusedMF<LT, BGK>(fin, nat, CollisionParams<LT, BGK>{omega}, GuoForce{F}); }
            else        { pullCollideFusedMF<LT, BGK>(fin, nat, CollisionParams<LT, BGK>{omega}, NoForce{}); }
            double effect = 0;
            for (amrex::MFIter mfi(fin); mfi.isValid(); ++mfi) {
                auto const& a = nat.const_array(mfi);
                auto const& b = fout.const_array(mfi);
                amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                    for (int n = 0; n < Q; ++n) { effect = std::max(effect, std::abs(double(a(i, j, k, n) - b(i, j, k, n)))); }
                });
            }
            check(effect > 1e-7, tag, "target velocity changes the result vs pullCollideFusedMF", effect);

            // target := streamed hydrodynamic velocity  ==>  the ordinary collide
            amrex::MultiFab ut2(ba, dm, D, 0, info), fout2(ba, dm, Q, 0, info);
            amrex::MultiFab::Copy(ut2, u_o, 0, 0, D, 0);
            fout2.setVal(0);
            amrex::MultiFab rho_o2(ba, dm, 1, 0, info), u_o2(ba, dm, D, 0, info);
            if (forced) { pullCollideFixedVelocityMF<LT, BGK>(fin, fout2, ut2, rho_o2, u_o2, CollisionParams<LT, BGK>{omega}, GuoForce{F}); }
            else        { pullCollideFixedVelocityMF<LT, BGK>(fin, fout2, ut2, rho_o2, u_o2, CollisionParams<LT, BGK>{omega}, NoForce{}); }
            double dnat = 0;
            for (amrex::MFIter mfi(fin); mfi.isValid(); ++mfi) {
                auto const& a = nat.const_array(mfi);
                auto const& b = fout2.const_array(mfi);
                amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                    for (int n = 0; n < Q; ++n) { dnat = std::max(dnat, std::abs(double(a(i, j, k, n) - b(i, j, k, n)))); }
                });
            }
            checkLE(dnat, 1e-14, tag, "u_target = streamed velocity reproduces pullCollideFusedMF");
        }
    }

    // Fixed point (no force): uniform feq(rho0, u0) with u_target = u0 comes back unchanged
    {
        Vec u0{};
        for (int d = 0; d < D; ++d) { u0[d] = 0.03 * (d + 1); }
        const Real rho0 = 1.07;
        amrex::MultiFab f0(ba, dm, Q, 1, info), ut0(ba, dm, D, 0, info);
        for (amrex::MFIter mfi(f0); mfi.isValid(); ++mfi) {
            auto const& a = f0.array(mfi);
            amrex::LoopOnCpu(mfi.fabbox(), [&] (int i, int j, int k) {
                for (int n = 0; n < Q; ++n) { a(i, j, k, n) = feqCell<LT>(rho0, u0, n); }
            });
            auto const& u = ut0.array(mfi);
            amrex::LoopOnCpu(ut0[mfi].box(), [&] (int i, int j, int k) {   // ut0 has no ghost cells
                for (int d = 0; d < D; ++d) { u(i, j, k, d) = u0[d]; }
            });
        }
        amrex::MultiFab fo(ba, dm, Q, 0, info), ro(ba, dm, 1, 0, info), uo(ba, dm, D, 0, info);
        pullCollideFixedVelocityMF<LT, BGK>(f0, fo, ut0, ro, uo, CollisionParams<LT, BGK>{0.9}, NoForce{});
        double err = 0, err_r = 0, err_u = 0;
        for (amrex::MFIter mfi(f0); mfi.isValid(); ++mfi) {
            auto const& a = f0.const_array(mfi);
            auto const& b = fo.const_array(mfi);
            auto const& r = ro.const_array(mfi);
            auto const& u = uo.const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                for (int n = 0; n < Q; ++n) { err = std::max(err, std::abs(double(a(i, j, k, n) - b(i, j, k, n)))); }
                err_r = std::max(err_r, std::abs(double(r(i, j, k, 0) - rho0)));
                for (int d = 0; d < D; ++d) { err_u = std::max(err_u, std::abs(double(u(i, j, k, d) - u0[d]))); }
            });
        }
        checkLE(err, 1e-14, name, "feq(rho, u_t) is a fixed point of the fixed-velocity collide");
        checkLE(err_r, 1e-14, name, "fixed point: scratch rho");
        checkLE(err_u, 1e-14, name, "fixed point: scratch velocity");
    }

    // ── computeVelocityResetDelta / applyVelocityResetDelta ─────────────
    // fully periodic: every source is a fluid cell; all walls: sources outside the box are not
    const amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(4.0, 4.0, 4.0)});
    const amrex::Geometry geomPer(ba.minimalBox(), rb, 0, {AMREX_D_DECL(1, 1, 1)});
    const amrex::Geometry geomWall(ba.minimalBox(), rb, 0, {AMREX_D_DECL(0, 0, 0)});
    for (int forced = 0; forced < 2; ++forced) {
        amrex::MultiFab fp(ba, dm, Q, 0, info), delta(ba, dm, Q, 1, info);
        for (amrex::MFIter mfi(fp); mfi.isValid(); ++mfi) {
            auto const& a = fp.array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                for (int n = 0; n < Q; ++n) { a(i, j, k, n) = LT::weights(n) * (1.0 + 0.1 * uni(rng)); }
            });
        }
        auto computeDelta = [&](amrex::MultiFab& f, amrex::MultiFab& d) {
            d.setVal(0);
            if (forced) { computeVelocityResetDelta<LT>(f, ut, geomPer, d, GuoForce{F}); }
            else        { computeVelocityResetDelta<LT>(f, ut, geomPer, d, NoForce{}); }
        };
        computeDelta(fp, delta);

        // f_p + delta: same mass, hydrodynamic velocity = target
        amrex::MultiFab fnew(ba, dm, Q, 0, info);
        amrex::MultiFab::Copy(fnew, fp, 0, 0, Q, 0);
        amrex::MultiFab::Add(fnew, delta, 0, 0, Q, 0);
        double err_dsum = 0, err_mass = 0, err_u = 0, dmax = 0;
        for (amrex::MFIter mfi(fp); mfi.isValid(); ++mfi) {
            auto const& a = fnew.const_array(mfi);
            auto const& o = fp.const_array(mfi);
            auto const& dl = delta.const_array(mfi);
            auto const& uti = ut.const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                Real m0 = 0, m1 = 0, ds = 0;
                for (int n = 0; n < Q; ++n) {
                    m0 += o(i, j, k, n); m1 += a(i, j, k, n); ds += dl(i, j, k, n);
                    dmax = std::max(dmax, std::abs(double(dl(i, j, k, n))));
                }
                err_dsum = std::max(err_dsum, std::abs(double(ds)));
                err_mass = std::max(err_mass, std::abs(double(m1 - m0)));
                for (int d = 0; d < D; ++d) {
                    Real mom = 0;
                    for (int n = 0; n < Q; ++n) { mom += cComp<LT>(n, d) * a(i, j, k, n); }
                    const Real uh = (mom + (forced ? Real(0.5) * F[d] : Real(0))) / m1;
                    err_u = std::max(err_u, std::abs(double(uh - uti(i, j, k, d))));
                }
            });
        }
        const std::string tag = std::string(name) + (forced ? " Guo" : " NoForce");
        checkLE(err_dsum, 1e-14, tag, "reset delta sums to zero (mass kept)");
        checkLE(err_mass, 1e-14, tag, "f_p + delta keeps sum f");
        checkLE(err_u, 1e-13, tag, "f_p + delta has the target hydrodynamic velocity");
        check(dmax > 1e-6, tag, "reset delta is non-trivial (non-vacuous)", dmax);

        // idempotent: the delta of the corrected populations vanishes
        amrex::MultiFab delta2(ba, dm, Q, 1, info);
        computeDelta(fnew, delta2);
        double idem = 0;
        for (int c = 0; c < Q; ++c) { idem = std::max(idem, double(delta2.norm0(c))); }
        checkLE(idem, 1e-14, tag, "reset is idempotent (delta of corrected f is 0)");
    }
    {
        // delta = 0 on feq(rho, u_target) (no force)
        amrex::MultiFab fp(ba, dm, Q, 0, info), delta(ba, dm, Q, 1, info);
        for (amrex::MFIter mfi(fp); mfi.isValid(); ++mfi) {
            auto const& a = fp.array(mfi);
            auto const& uti = ut.const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                Vec u{};
                for (int d = 0; d < D; ++d) { u[d] = uti(i, j, k, d); }
                for (int n = 0; n < Q; ++n) { a(i, j, k, n) = feqCell<LT>(0.98, u, n); }
            });
        }
        delta.setVal(0);
        computeVelocityResetDelta<LT>(fp, ut, geomPer, delta, NoForce{});
        double d = 0;
        for (int c = 0; c < Q; ++c) { d = std::max(d, double(delta.norm0(c))); }
        checkLE(d, 1e-14, name, "reset delta vanishes on feq(rho, u_target)");
    }
    {
        // non-periodic domain: a cell x gets delta = 0 as soon as one of its sources x - c_n
        // lies outside the domain; the other cells are unchanged
        const amrex::Box dom = ba.minimalBox();
        amrex::MultiFab fp(ba, dm, Q, 0, info);
        amrex::MultiFab dA(ba, dm, Q, 1, info), dB(ba, dm, Q, 1, info);
        for (amrex::MFIter mfi(fp); mfi.isValid(); ++mfi) {
            auto const& a = fp.array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                for (int n = 0; n < Q; ++n) { a(i, j, k, n) = LT::weights(n) * (1.0 + 0.1 * uni(rng)); }
            });
        }
        dA.setVal(0); dB.setVal(0);
        computeVelocityResetDelta<LT>(fp, ut, geomPer, dA, NoForce{});
        computeVelocityResetDelta<LT>(fp, ut, geomWall, dB, NoForce{});
        double err = 0; long n_zeroed = 0, n_kept = 0;
        for (amrex::MFIter mfi(fp); mfi.isValid(); ++mfi) {
            auto const& a = dA.const_array(mfi);
            auto const& b = dB.const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                bool affected = false;
                for (int n = 0; n < Q; ++n) {
                    const amrex::IntVect src(AMREX_D_DECL(i - int(cComp<LT>(n, 0)), j - int(cComp<LT>(n, 1)),
                                                          k - int(cComp<LT>(n, 2))));
                    if (!dom.contains(src)) { affected = true; }
                }
                for (int n = 0; n < Q; ++n) {
                    const double expect = affected ? 0.0 : double(a(i, j, k, n));
                    err = std::max(err, std::abs(double(b(i, j, k, n)) - expect));
                }
                (affected ? n_zeroed : n_kept) += 1;
            });
        }
        checkLE(err, 0.0, name, "cells with a source outside a non-periodic domain get delta = 0, the others are unchanged");
        check(n_zeroed >= 2 && n_kept >= 2, name, "domain-edge test is non-vacuous", double(n_zeroed));
    }
    {
        // applyVelocityResetDelta: f_post(y,n) += delta(y + c_n, n), ghosts of delta included
        amrex::MultiFab fpost(ba, dm, Q, 0, info), orig(ba, dm, Q, 0, info), delta(ba, dm, Q, 1, info);
        for (amrex::MFIter mfi(fpost); mfi.isValid(); ++mfi) {
            auto const& a = fpost.array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                for (int n = 0; n < Q; ++n) { a(i, j, k, n) = LT::weights(n) * (1.0 + 0.1 * uni(rng)); }
            });
            auto const& dl = delta.array(mfi);
            amrex::LoopOnCpu(delta[mfi].box(), [&] (int i, int j, int k) {   // including its ghost layer
                for (int n = 0; n < Q; ++n) { dl(i, j, k, n) = 1e-3 * uni(rng); }
            });
        }
        amrex::MultiFab::Copy(orig, fpost, 0, 0, Q, 0);
        applyVelocityResetDelta<LT>(fpost, delta);
        double err = 0, moved = 0;
        for (amrex::MFIter mfi(fpost); mfi.isValid(); ++mfi) {
            auto const& a = fpost.const_array(mfi);
            auto const& o = orig.const_array(mfi);
            auto const& dl = delta.const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                for (int n = 0; n < Q; ++n) {
                    const int ii = i + int(cComp<LT>(n, 0));
                    const int jj = j + int(cComp<LT>(n, 1));
                    const int kk = (D == 3) ? k + int(cComp<LT>(n, 2)) : k;
                    const Real expect = o(i, j, k, n) + dl(ii, jj, kk, n);
                    err = std::max(err, std::abs(double(a(i, j, k, n) - expect)));
                    moved = std::max(moved, std::abs(double(a(i, j, k, n) - o(i, j, k, n))));
                }
            });
        }
        checkLE(err, 1e-15, name, "apply pushes delta(y + c_n, n) onto f_post(y, n)");
        check(moved > 1e-5, name, "apply changes f_post (non-vacuous)", moved);
    }
}

// relaxDensityChange splits the change of rho into its mean and the rest (fluid cells = rho > 0)
void testDensityChange()
{
    amrex::Print() << "  relaxDensityChange / meanDensityMode / relaxMeanDriftWarning\n";
    amrex::BoxArray ba(amrex::Box(amrex::IntVect(0), amrex::IntVect(3)));
    ba.maxSize(2);
    amrex::DistributionMapping dm(ba);
    const amrex::MFInfo info = amrex::MFInfo().SetArena(amrex::The_Pinned_Arena());
    amrex::MultiFab prev(ba, dm, 1, 0, info), cur(ba, dm, 1, 0, info);
    const amrex::IntVect solid(AMREX_D_DECL(2, 1, 1));   // one "solid" cell: rho = 0 in both fields
    auto fill = [&](double shift, double bump) {
        for (amrex::MFIter mfi(prev); mfi.isValid(); ++mfi) {
            auto const& p = prev.array(mfi);
            auto const& c = cur.array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                const bool is_solid = (amrex::IntVect(AMREX_D_DECL(i, j, k)) == solid);
                p(i, j, k) = is_solid ? 0.0 : 1.0 + 0.01 * i;
                // uniform shift everywhere plus a bump at the cell (0,0,0)
                c(i, j, k) = is_solid ? 0.0 : p(i, j, k) + shift + ((i == 0 && j == 0 && k == 0) ? bump : 0.0);
            });
        }
    };
    // a uniform creep alone: all the change is "mean", none "fluct"
    fill(3e-6, 0.0);
    RelaxDensityChange d = relaxDensityChange(cur, prev);
    checkLE(std::abs(d.mean - 3e-6), 1e-15, "density", "uniform creep shows up as the mean (solid cell excluded)");
    checkLE(d.fluct, 1e-15, "density", "uniform creep leaves no shape change");
    // a localized change on top: the mean moves by bump/N_fluid, the shape change is the bump
    fill(3e-6, 1e-3);
    d = relaxDensityChange(cur, prev);
    double nfluid = 1;
    for (int dd = 0; dd < AMREX_SPACEDIM; ++dd) { nfluid *= 4; }
    nfluid -= 1;
    checkLE(std::abs(d.mean - (3e-6 + 1e-3 / nfluid)), 1e-15, "density", "mean of a localized change");
    checkLE(std::abs(d.fluct - 1e-3 * (1.0 - 1.0 / nfluid)), 1e-15, "density", "shape change of a localized change");
    // mean of 1 + 0.01 i over the fluid cells: i averages 1.5 over the N = 4^D cells, the solid cell has i = 2
    checkLE(std::abs(relaxMeanDensity(prev) - (1.0 + 0.01 * (1.5 * (nfluid + 1.0) - 2.0) / nfluid)), 1e-14, "density",
            "relaxMeanDensity averages the fluid cells only");

    // what sets the mean density: Anchored beats OpenUnanchored beats Conserved
    using V = std::vector<std::string>;
    for (const char* n : {"PressureOutlet", "Inflow", "InflowParabolic"}) {
        check(meanDensityMode(V{"NoSlip", n, "Outflow", "Periodic"}) == MeanDensityMode::Anchored, "mode",
              std::string(n) + " makes the mean density anchored");
    }
    check(meanDensityMode(V{"Outflow", "NoSlip", "MovingWall"}) == MeanDensityMode::OpenUnanchored, "mode",
          "Outflow without an anchoring face is open, unanchored");
    check(meanDensityMode(V{"NoSlip", "MovingWall", "Periodic", "Periodic"}) == MeanDensityMode::Conserved, "mode",
          "walls and periodic faces conserve the mean density");

    // drift warning: silent below tol, names the cause per mode above it
    check(relaxMeanDriftWarning(MeanDensityMode::Conserved, true, 5e-12, 10, 1e-10).empty(), "drift",
          "no warning when the mean change is below tol");
    check(relaxMeanDriftWarning(MeanDensityMode::Conserved, false, -5e-17, 1, 1e-30).empty(), "drift",
          "no warning for round-off, however small tol is");
    check(relaxMeanDriftWarning(MeanDensityMode::OpenUnanchored, false, -3e-6, 10, 1e-9).find("Outflow")
          != std::string::npos, "drift", "open, unanchored drift points at the Outflow");
    check(relaxMeanDriftWarning(MeanDensityMode::Conserved, true, 3e-6, 10, 1e-9).find("Bouzidi")
          != std::string::npos, "drift", "conserved drift with EB points at the Bouzidi walls");
    check(relaxMeanDriftWarning(MeanDensityMode::Anchored, false, 3e-6, 10, 1e-9).find("flux-compatible")
          != std::string::npos, "drift", "anchored drift points at flux compatibility");
}

// relaxPopulationChange: one-step change of f with the local density change scaled out
#if (AMREX_SPACEDIM == 2)
void testPopulationChange()
{
    amrex::Print() << "  relaxPopulationChange\n";
    constexpr int Q = 5;
    amrex::BoxArray ba(amrex::Box(amrex::IntVect(0), amrex::IntVect(3)));
    ba.maxSize(2);
    amrex::DistributionMapping dm(ba);
    const amrex::MFInfo info = amrex::MFInfo().SetArena(amrex::The_Pinned_Arena());
    amrex::MultiFab f_old(ba, dm, Q, 0, info), f_new(ba, dm, Q, 0, info);
    const amrex::IntVect bump(AMREX_D_DECL(1, 2, 0));
    // scale: per-cell density rescale; dn: mass-neutral +d / -d on populations 1 / 3 at `bump`;
    auto fill = [&](double scale, double dn) {
        for (amrex::MFIter mfi(f_old); mfi.isValid(); ++mfi) {
            auto const& o = f_old.array(mfi);
            auto const& w = f_new.array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                for (int n = 0; n < Q; ++n) {
                    o(i, j, k, n) = 0.1 + 0.01 * n + 0.001 * (i + 2 * j + 3 * k);
                    w(i, j, k, n) = o(i, j, k, n) * (1.0 + scale * (1 + i));
                    if (iv == bump && n == 1) { w(i, j, k, n) += dn; }
                    if (iv == bump && n == 3) { w(i, j, k, n) -= dn; }
                }
            });
        }
    };
    fill(0.0, 0.0);
    checkLE(relaxPopulationChange<D2Q5>(f_new, f_old), 1e-16, "popchange", "unchanged state");
    fill(2e-3, 0.0);
    checkLE(relaxPopulationChange<D2Q5>(f_new, f_old), 1e-15, "popchange",
            "a pure (non-uniform) density rescale is scaled out");
    fill(0.0, 1e-4);
    checkLE(std::abs(relaxPopulationChange<D2Q5>(f_new, f_old) - 1e-4), 1e-15, "popchange",
            "a mass-neutral change of the populations is measured exactly");
}

#endif // AMREX_SPACEDIM == 2

void testPureHelpers()
{
    amrex::Print() << "  parseInitStrategy / relaxOutcome\n";
    check(parseInitStrategy("equilibrium") == InitStrategy::Equilibrium, "parse", "equilibrium");
    check(parseInitStrategy("relax") == InitStrategy::FixedVelocityRelax, "parse", "relax");
    bool threw = false;
    try { parseInitStrategy("bogus"); } catch (const std::exception&) { threw = true; }
    check(threw, "parse", "unknown strategy aborts");

    // residual < tol -> converged, whatever the iteration count
    check(relaxOutcome(1e-12, 1e-10, 5, 100, false) == RelaxOutcome::Converged, "outcome", "converged");
    check(relaxOutcome(1e-12, 1e-10, 100, 100, false) == RelaxOutcome::Converged, "outcome", "converged on the last iteration");
    check(relaxOutcome(1e-12, 1e-10, 100, 100, true) == RelaxOutcome::Converged, "outcome", "converged, run_on_max irrelevant");
    // not converged, iterations left
    check(relaxOutcome(1e-3, 1e-10, 5, 100, false) == RelaxOutcome::Continue, "outcome", "continue");
    check(relaxOutcome(1e-3, 1e-10, 99, 100, false) == RelaxOutcome::Continue, "outcome", "continue one before the cap");
    // cap reached
    check(relaxOutcome(1e-3, 1e-10, 100, 100, false) == RelaxOutcome::MaxIterAbort, "outcome", "abort at the cap");
    check(relaxOutcome(1e-3, 1e-10, 100, 100, true) == RelaxOutcome::MaxIterPass, "outcome", "warn-and-continue at the cap");
    // residual equal to tol is not converged (strict <)
    check(relaxOutcome(1e-10, 1e-10, 3, 100, false) == RelaxOutcome::Continue, "outcome", "residual == tol is not converged");
    // huge tol: converged at the first check
    check(relaxOutcome(0.5, 1e9, 1, 100, false) == RelaxOutcome::Converged, "outcome", "huge tol converges at once");
}

// ════════════════════════════════════════════════════════════════════════════
// Simulation level
// ════════════════════════════════════════════════════════════════════════════

enum class Wall { Periodic, ClosedBox, Lid };

struct Cfg {
    std::vector<int> ncells;
    int max_grid = 64;
    std::string lattice;
    Wall wall = Wall::Periodic;
    Real accel = 0;                       // physical acceleration along x; 0 = no forcing
    std::string strategy = "relax";
    int max_iter = 20000;
    Real tol = 1e-12;
    int check_interval = 10;
    int final_reset = 1;
    int run_on_max = 0;
    int chk_int = 0;
    std::string restart;
    bool eb = false;
    Real outlet_rho = 0;                  // > 0: PressureOutlet at the +x face with this physical density
    Real inflow_u = 0;                    // > 0: Inflow at the -x face with this physical normal velocity
};

const std::string kChkPrefix = "test_init_relax_chk";

// Re-add (shadow) every key a run needs; ParmParse returns the last definition,
// so successive calls reconfigure back-to-back simulations.
void setup(const Cfg& c)
{
    {
        amrex::ParmParse pp("grid");
        pp.addarr("ncells", c.ncells);
        pp.add("max_grid_size", c.max_grid);
        pp.add("n_ghost", 1);
    }
    {
        amrex::ParmParse pp("sim");
        pp.add("max_step", 50);
        pp.add("stop_time", -1.0);
    }
    {
        amrex::ParmParse pp("lbm");
        pp.remove("tau");
        pp.remove("u_lat");
        pp.add("lattice_type", c.lattice);
        if (c.wall == Wall::Lid) { pp.add("u_lat", 0.1); } else { pp.add("tau", 0.8); }
    }
    {
        amrex::ParmParse pp("units");
        pp.add("ref_length", 1.0);
        pp.add("ref_velocity", 1.0);
        pp.add("ref_density", 1.0);
        pp.add("Re", c.wall == Wall::Lid ? 10.0 : 1.0);
    }
    {
        amrex::ParmParse pp("bc");
        pp.remove("hiy_Uwall");
        const std::string type = (c.wall == Wall::Periodic) ? "Periodic" : "NoSlip";
        std::vector<std::string> lo(AMREX_SPACEDIM, type), hi(AMREX_SPACEDIM, type);
        if (c.wall == Wall::Lid) {
            hi[1] = "MovingWall";
            std::vector<Real> lid(AMREX_SPACEDIM, 0.0);
            lid[0] = 1.0;
            pp.addarr("hiy_Uwall", lid);
        }
        pp.remove("hix_rho");
        if (c.outlet_rho > Real(0)) {
            hi[0] = "PressureOutlet";
            pp.add("hix_rho", c.outlet_rho);
        }
        pp.remove("lox_Uin");
        if (c.inflow_u > Real(0)) {
            lo[0] = "Inflow";
            std::vector<Real> uin(AMREX_SPACEDIM, 0.0);
            uin[0] = c.inflow_u;
            pp.addarr("lox_Uin", uin);
        }
        pp.addarr("lo_type", lo);
        pp.addarr("hi_type", hi);
    }
    {
        amrex::ParmParse pp("geometry");
        const bool unit_box = (c.wall == Wall::Lid) || c.eb;
        const Real lo = c.eb ? Real(-0.5) : Real(0.0);
        std::vector<Real> prob_lo(AMREX_SPACEDIM, lo), prob_hi(AMREX_SPACEDIM, lo + Real(1.0));
        if (!unit_box) { for (int d = 0; d < AMREX_SPACEDIM; ++d) { prob_hi[d] = Real(c.ncells[d]); } }
        pp.addarr("prob_lo", prob_lo);
        pp.addarr("prob_hi", prob_hi);
        pp.add("type", std::string("box"));
        pp.add("use_eb", c.eb ? 1 : 0);
    }
    {
        amrex::ParmParse pp("forcing");
        pp.remove("accel");
        if (c.accel != Real(0)) {
            std::vector<Real> a(AMREX_SPACEDIM, 0.0);
            a[0] = c.accel;
            pp.addarr("accel", a);
        }
    }
    {
        amrex::ParmParse pp("init");
        pp.add("strategy", c.strategy);
        pp.add("max_iter", c.max_iter);
        pp.add("tol", c.tol);
        pp.add("check_interval", c.check_interval);
        pp.add("final_reset", c.final_reset);
        pp.add("run_on_max", c.run_on_max);
    }
    {
        amrex::ParmParse pp("amr");
        pp.remove("restart");
        pp.add("plot_int", 0);
        pp.add("chk_int", c.chk_int);
        pp.add("check_file", kChkPrefix);
        if (!c.restart.empty()) { pp.add("restart", c.restart); }
    }
}

Real maxAbsDiff(const amrex::MultiFab& a, const amrex::MultiFab& b, int nghost)
{
    amrex::MultiFab d(a.boxArray(), a.DistributionMap(), a.nComp(), nghost);
    amrex::MultiFab::Copy(d, a, 0, 0, a.nComp(), nghost);
    amrex::MultiFab::Subtract(d, b, 0, 0, a.nComp(), nghost);
    Real m = 0;
    for (int c = 0; c < d.nComp(); ++c) { m = std::max(m, d.norm0(c, nghost)); }
    return m;
}

Real maxAbsDiffAnyLayout(const amrex::MultiFab& a, const amrex::MultiFab& b)
{
    amrex::MultiFab a_on_b(b.boxArray(), b.DistributionMap(), b.nComp(), 0);
    a_on_b.ParallelCopy(a, 0, 0, b.nComp());
    return maxAbsDiff(a_on_b, b, 0);
}

amrex::MultiFab copyOf(const amrex::MultiFab& src, int nghost)
{
    amrex::MultiFab dst(src.boxArray(), src.DistributionMap(), src.nComp(), nghost);
    amrex::MultiFab::Copy(dst, src, 0, 0, src.nComp(), nghost);
    return dst;
}

// max_n |f(valid cells) - feq(rho, u)| over all cells, uniform (rho, u)
template <typename LT>
Real maxDevFromFeq(const amrex::MultiFab& f, Real rho, Vec const& u)
{
    Real m = 0;
    for (amrex::MFIter mfi(f); mfi.isValid(); ++mfi) {
        auto const& a = f.const_array(mfi);
        amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
            for (int n = 0; n < LT::Q; ++n) { m = std::max(m, std::abs(a(i, j, k, n) - feqCell<LT>(rho, u, n))); }
        });
    }
    amrex::ParallelDescriptor::ReduceRealMax(m);
    return m;
}

Real maxAbsField(const amrex::MultiFab& mf, int comp)
{
    return mf.norm0(comp, 0);
}

// Lid-driven (closed box + moving lid) fixed-velocity relaxation: u_target = 0 inside,
// the lid injects momentum every pseudo-step, so the relaxed state is non-trivial.
Cfg lidCfg(const std::vector<int>& n, int mg, const std::string& lat)
{
    Cfg c;
    c.ncells = n; c.max_grid = mg; c.lattice = lat; c.wall = Wall::Lid;
    c.tol = 1e-11; c.check_interval = 20; c.max_iter = 40000;
    return c;
}

template <typename LT>
void testSimUniform(const std::string& lat, const std::vector<int>& n, int mg)
{
    const std::string tag = lat + " uniform periodic, mg " + std::to_string(mg);
    amrex::Print() << "  " << tag << "\n";
    constexpr int D = AMREX_SPACEDIM;

    // (1) no force: the seed feq(1, 0) is already a fixed point
    {
        Cfg c; c.ncells = n; c.max_grid = mg; c.lattice = lat; c.check_interval = 1;   // first usable check: iteration 2
        setup(c);
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        sim->initialize();
        Vec zero{};
        checkLE(maxDevFromFeq<LT>(sim->f(), 1.0, zero), 1e-14, tag, "no force: f stays feq(1,0)");
        check(sim->time() == Real(0), tag, "no force: time() == 0");
        check(sim->startStep() == 0, tag, "no force: startStep() == 0");
        for (int d = 0; d < D; ++d) { checkLE(maxAbsField(sim->vel(), d), 1e-14, tag, "no force: u stays 0"); }
        checkLE(std::abs(sim->rho().min(0) - 1.0) + std::abs(sim->rho().max(0) - 1.0), 1e-14, tag, "no force: rho stays 1");
    }

    // (2) forced: fixed point reports u_target + F/(omega rho) unless the reset pass pins it
    for (int final_reset = 1; final_reset >= 0; --final_reset) {
        Cfg c; c.ncells = n; c.max_grid = mg; c.lattice = lat; c.accel = 0.02;
        c.check_interval = 1; c.tol = 1e-14; c.final_reset = final_reset;
        setup(c);
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        sim->initialize();
        const Real F = sim->units().toLatticeAcceleration(c.accel);
        // the offset uses the rate momentum relaxes at (BGK omega, TRT/MRT omega-)
        const Real expect_ux = final_reset ? Real(0) : F / sim->collisionRates().omega_minus;
        const std::string t2 = tag + (final_reset ? " forced, final_reset=1" : " forced, final_reset=0");
        check(std::abs(F) > 1e-6, t2, "forcing is non-trivial", F);
        checkLE(std::abs(sim->vel().max(0) - expect_ux), 1e-11, t2, "reported u_x = target (reset) or F/omega (no reset), max");
        checkLE(std::abs(sim->vel().min(0) - expect_ux), 1e-11, t2, "reported u_x, min (uniform)");
        for (int d = 1; d < D; ++d) { checkLE(maxAbsField(sim->vel(), d), 1e-12, t2, "transverse u stays 0"); }
        check(sim->time() == Real(0) && sim->startStep() == 0, t2, "time and start step untouched");
    }
}

template <typename LT>
void testSimLid(const std::string& lat, const std::vector<int>& n)
{
    const std::string tag = lat + " lid box";
    amrex::Print() << "  " << tag << "\n";
    const Real ncell_total = [&] { Real t = 1; for (int v : n) { t *= v; } return t; }();

    // single box
    Cfg c1 = lidCfg(n, 64, lat);
    setup(c1);
    amrex::MultiFab f_single;
    {
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        sim->initialize();
        f_single = copyOf(sim->f(), 0);
        check(sim->time() == Real(0) && sim->startStep() == 0, tag, "time and start step untouched");

        // mass conserved by the relaxation (m_rho holds lattice density of the relaxed state)
        const Real mass = sim->rho().sum(0);
        checkLE(std::abs(mass - ncell_total) / ncell_total, 1e-10, tag, "relaxation conserves mass");

        // non-vacuous: differs from the equilibrium seed
        Vec zero{};
        const Real dev = maxDevFromFeq<LT>(sim->f(), 1.0, zero);
        check(dev > 1e-6, tag, "relaxed f differs from the equilibrium seed", dev);

        // reset pass: every cell whose streaming sources are all valid cells (index 1..N-2
        // in every direction) reports exactly the target velocity (0); wall cells need not
        {
            const amrex::MultiFab& v = sim->vel();
            Real interior = 0, wall = 0;
            for (amrex::MFIter mfi(v); mfi.isValid(); ++mfi) {
                auto const& a = v.const_array(mfi);
                amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                    bool inner = true;
                    const int idx[3] = {i, j, k};
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) { inner = inner && idx[d] >= 1 && idx[d] <= n[d] - 2; }
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        (inner ? interior : wall) = std::max(inner ? interior : wall, std::abs(a(i, j, k, d)));
                    }
                });
            }
            checkLE(interior, 1e-12, tag, "reset pins the reported velocity to the target away from walls");
            check(wall > 1e-6, tag, "wall-adjacent cells are not pinned (the lid drives them)", wall);
        }

        // the macroscopic-update cache is intact: updateMacroscopic(0) must run (SI conversion)
        // and equal the hand-computed moments of the streamed populations.
        amrex::MultiFab fs(sim->f().boxArray(), sim->f().DistributionMap(), LT::Q, 0);
        streamMF<LT>(sim->f(), fs, sim->geom());
        amrex::MultiFab rho_ref(fs.boxArray(), fs.DistributionMap(), 1, 0);
        amrex::MultiFab vel_ref(fs.boxArray(), fs.DistributionMap(), AMREX_SPACEDIM, 0);
        computeMacroscopic<LT>(fs, rho_ref, vel_ref);
        sim->updateMacroscopic(0, /*phys=*/true);
        const Real to_lat = sim->units().toLatticeVelocity(Real(1.0));
        amrex::MultiFab vel_lat = copyOf(sim->vel(), 0);
        vel_lat.mult(to_lat, 0, AMREX_SPACEDIM, 0);
        checkLE(maxAbsDiff(vel_lat, vel_ref, 0), 1e-12, tag,
                "updateMacroscopic(0) after relax gives the moments of f in SI (cache untouched)");
        check(maxAbsField(vel_ref, 0) > 1e-4, tag, "macroscopic check is non-vacuous", maxAbsField(vel_ref, 0));
    }

    // multi box: identical state
    Cfg c2 = lidCfg(n, 4, lat);
    setup(c2);
    {
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        sim->initialize();
        const Real d = maxAbsDiffAnyLayout(f_single, sim->f());
        // both runs stop at the same pseudo-step (the residual is a max / mean over the same data,
        // identical to ~1e-16), so the states agree to round-off; 1e-10 stays far below any
        // real layout error and above the convergence tolerance's reach if the stop step differed
        checkLE(d, 1e-10, tag + " multi-box", "relaxed f independent of max_grid_size");
    }
}

// Closed box with a PressureOutlet at +x imposing a density different from the initial one:
// the quiescent target is a consistent fixed point (uniform rho = rho_out, u = 0) but the
// density level has to be carried in through the outlet, so the MEAN density keeps changing
// long after the field is smooth. The relaxation must keep going until the level has arrived.
template <typename LT>
void testSimOpenBC(const std::string& lat, const std::vector<int>& n)
{
    const std::string tag = lat + " PressureOutlet anchor";
    amrex::Print() << "  " << tag << "\n";
    Cfg c;
    c.ncells = n; c.lattice = lat; c.wall = Wall::ClosedBox;
    c.outlet_rho = 1.05; c.tol = 1e-11; c.check_interval = 10; c.max_iter = 20000; c.run_on_max = 0;
    setup(c);
    InputParser params;
    std::unique_ptr<ISimulation> sim = makeSimulation(params);
    bool threw = false;
    try { sim->initialize(); } catch (const std::exception& e) { threw = true; amrex::Print() << "    " << e.what() << "\n"; }
    check(!threw, tag, "relaxation with an anchoring open boundary converges (no abort)");
    if (threw) { return; }

    const Real rho_out = sim->units().toLatticeDensity(c.outlet_rho);
    Real ncells = 1;
    for (int v : n) { ncells *= v; }
    const Real mean = sim->rho().sum(0) / ncells;
    check(std::abs(rho_out - Real(1)) > 0.04, tag, "the outlet density differs from the seed (non-vacuous)", rho_out);
    checkLE(std::abs(mean - rho_out), 1e-6, tag, "mean density has reached the outlet density");
    checkLE(std::max(std::abs(sim->rho().max(0) - rho_out), std::abs(sim->rho().min(0) - rho_out)), 1e-6, tag,
            "density is uniform at the outlet value");
    check(sim->time() == Real(0) && sim->startStep() == 0, tag, "time and start step untouched");
}

// Flux-incompatible open target: an Inflow into a closed box with a quiescent target has no
// fixed point (the injected mass has nowhere to go, the mean density grows without end).
// The density shape and the velocity can still look settled, so this must NOT be reported
// as converged: the mean counts in the Anchored mode and max_iter is reached.
template <typename LT>
void testSimIncompatibleInflow(const std::string& lat, const std::vector<int>& n)
{
    const std::string tag = lat + " incompatible Inflow target";
    amrex::Print() << "  " << tag << "\n";
    Cfg c;
    c.ncells = n; c.lattice = lat; c.wall = Wall::ClosedBox;
    c.inflow_u = 1.0; c.tol = 1e-10; c.check_interval = 10; c.max_iter = 3000; c.run_on_max = 0;
    setup(c);
    InputParser params;
    std::unique_ptr<ISimulation> sim = makeSimulation(params);
    bool threw = false;
    std::string what;
    try { sim->initialize(); } catch (const std::exception& e) { threw = true; what = e.what(); }
    check(threw && what.find("max_iter") != std::string::npos, tag,
          "an Inflow into a quiescent closed box is not reported converged (aborts at max_iter)");
}

template <typename LT>
void testSimTermination(const std::string& lat, const std::vector<int>& n)
{
    const std::string tag = lat + " max_iter semantics";
    amrex::Print() << "  " << tag << "\n";

    // unreachable tol, tiny cap, run_on_max = 1: warns and still finishes initialize()
    {
        Cfg c = lidCfg(n, 64, lat);
        c.tol = 1e-30; c.max_iter = 7; c.check_interval = 3; c.run_on_max = 1;
        setup(c);
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        bool threw = false;
        try { sim->initialize(); } catch (const std::exception&) { threw = true; }
        check(!threw, tag, "run_on_max = 1 carries on after max_iter");
        check(sim->time() == Real(0), tag, "time() == 0 after a capped relaxation");
    }
    // same with run_on_max = 0: aborts with a message naming max_iter
    {
        Cfg c = lidCfg(n, 64, lat);
        c.tol = 1e-30; c.max_iter = 7; c.check_interval = 3; c.run_on_max = 0;
        setup(c);
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        std::string msg;
        bool threw = false;
        try { sim->initialize(); } catch (const std::exception& e) { threw = true; msg = e.what(); }
        check(threw, tag, "run_on_max = 0 aborts when max_iter is reached");
        check(msg.find("max_iter") != std::string::npos, tag, "abort message names max_iter: " + msg);
    }
    // an easy tolerance converges well before the cap
    {
        Cfg c = lidCfg(n, 64, lat);
        c.tol = 1e9; c.max_iter = 5; c.check_interval = 1; c.run_on_max = 0;
        setup(c);
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        bool threw = false;
        try { sim->initialize(); } catch (const std::exception&) { threw = true; }
        check(!threw, tag, "a huge tol converges at the first check, no abort");
    }
}

void testParserValidation()
{
    amrex::Print() << "  init.* input validation\n";
    Cfg c;
    c.ncells = std::vector<int>(AMREX_SPACEDIM, 4);
#if (AMREX_SPACEDIM == 2)
    c.lattice = "D2Q9";
#else
    c.lattice = "D3Q19";
#endif
    setup(c);
    {
        InputParser p;
        check(p.initStrategy() == "relax", "parser", "strategy read back");
        check(p.initMaxIter() == c.max_iter && p.initTol() == c.tol && p.initCheckInterval() == c.check_interval &&
              p.initFinalReset() && !p.initRunOnMax(), "parser", "values read back");
    }
    auto rejects = [&](const char* key, auto value, const char* what) {
        {
            amrex::ParmParse pp("init");
            pp.add(key, value);
        }
        InputParser p;
        bool threw = false;
        try {
            const std::string k = key;
            if (k == "max_iter") { p.initMaxIter(); }
            else if (k == "tol") { p.initTol(); }
            else if (k == "check_interval") { p.initCheckInterval(); }
            else if (k == "final_reset") { p.initFinalReset(); }
            else if (k == "run_on_max") { p.initRunOnMax(); }
        } catch (const std::exception&) { threw = true; }
        check(threw, "parser", what);
        setup(c);   // restore the valid values
    };
    rejects("max_iter", 0, "init.max_iter = 0 is rejected");
    rejects("tol", 0.0, "init.tol = 0 is rejected");
    rejects("tol", -1.0, "init.tol < 0 is rejected");
    rejects("check_interval", 0, "init.check_interval = 0 is rejected");
    rejects("final_reset", 2, "init.final_reset = 2 is rejected");
    rejects("run_on_max", -1, "init.run_on_max = -1 is rejected");

    // default strategy when the key is absent
    {
        amrex::ParmParse pp("init");
        pp.remove("strategy");
        InputParser p;
        check(p.initStrategy() == "equilibrium", "parser", "default strategy is equilibrium");
        setup(c);
    }
}

template <typename LT>
void testSimRestart(const std::string& lat, const std::vector<int>& n)
{
    const std::string tag = lat + " restart ignores init.*";
    amrex::Print() << "  " << tag << "\n";
    const std::string chk = checkpointName(kChkPrefix, 10);
    auto removeChk = [&] {
        if (amrex::ParallelDescriptor::IOProcessor()) {
            amrex::FileSystem::RemoveAll(chk);
            amrex::FileSystem::RemoveAll(checkpointName(kChkPrefix, 0));   // chk_int = 10 also writes step 0
        }
        amrex::ParallelDescriptor::Barrier();
    };
    removeChk();

    // run 10 steps with the equilibrium start, writing a checkpoint at step 10
    {
        Cfg c = lidCfg(n, 64, lat);
        c.strategy = "equilibrium"; c.chk_int = 10;
        setup(c);
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        sim->initialize();
        for (int step = 0; step <= 10; ++step) { sim->advance(); sim->writeOutput(step); }
    }
    check(checkpointExists(chk), tag, "checkpoint was written");

    // restart with relax (and odd init.*) vs restart with equilibrium: identical state
    amrex::MultiFab f_eq;
    for (const char* strategy : {"equilibrium", "relax"}) {
        Cfg c = lidCfg(n, 64, lat);
        c.strategy = strategy; c.restart = chk; c.max_iter = 1; c.tol = 1e-30; c.run_on_max = 0;
        setup(c);
        InputParser params;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        sim->initialize();
        check(sim->startStep() == 11, tag, "restart resumes after the checkpoint step");
        if (std::string(strategy) == "equilibrium") {
            f_eq = copyOf(sim->f(), 0);
        } else {
            checkLE(maxAbsDiffAnyLayout(f_eq, sim->f()), 0.0, tag, "relax on restart changes nothing");
        }
    }
    removeChk();
}

#ifdef AMREX_USE_EB
struct PopGuard {
    bool armed = false;
    ~PopGuard() { if (armed) { amrex::EB2::IndexSpace::pop(); } }
};

// Closed NoSlip box with the default EBFunc body (a solid box at the origin) and a body force
// that drives flow into the walls and the body.
template <typename LT>
void testSimEB(const std::string& lat, int N, int mg)
{
    const std::string tag = lat + " EB box " + std::to_string(N) + ", mg " + std::to_string(mg);
    amrex::Print() << "  " << tag << "\n";
    Cfg c;
    c.ncells = std::vector<int>(AMREX_SPACEDIM, N); c.max_grid = mg; c.lattice = lat;
    c.wall = Wall::ClosedBox; c.eb = true; c.accel = 20.0;
    c.tol = 1e-9; c.check_interval = 10; c.max_iter = 5000; c.run_on_max = 1;   // convergence is not asserted here

    auto fluidMass = [](const ISimulation& s, Real& solid_dirt) {
        const auto& vf = s.EBFactory().getVolFrac();
        Real mass = 0; solid_dirt = 0;
        const amrex::MFInfo pinned = amrex::MFInfo().SetArena(amrex::The_Pinned_Arena());
        amrex::MultiFab rho(s.rho().boxArray(), s.rho().DistributionMap(), 1, 0, pinned);
        amrex::MultiFab vel(s.vel().boxArray(), s.vel().DistributionMap(), AMREX_SPACEDIM, 0, pinned);
        amrex::MultiFab vfc(s.rho().boxArray(), s.rho().DistributionMap(), 1, 0, pinned);
        amrex::MultiFab::Copy(rho, s.rho(), 0, 0, 1, 0);
        amrex::MultiFab::Copy(vel, s.vel(), 0, 0, AMREX_SPACEDIM, 0);
        amrex::MultiFab::Copy(vfc, vf, 0, 0, 1, 0);
        amrex::Gpu::streamSynchronize();
        for (amrex::MFIter mfi(rho); mfi.isValid(); ++mfi) {
            auto const r = rho.const_array(mfi);
            auto const v = vel.const_array(mfi);
            auto const q = vfc.const_array(mfi);
            amrex::LoopOnCpu(mfi.validbox(), [&] (int i, int j, int k) {
                if (ebIsSolid(q(i, j, k))) {
                    solid_dirt = std::max(solid_dirt, std::abs(r(i, j, k)));
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) { solid_dirt = std::max(solid_dirt, std::abs(v(i, j, k, d))); }
                } else {
                    mass += r(i, j, k);
                }
            });
        }
        amrex::ParallelDescriptor::ReduceRealSum(mass);
        amrex::ParallelDescriptor::ReduceRealMax(solid_dirt);
        return mass;
    };

    Real mass_eq = 0, mass_rx = 0, dirt_eq = 0, dirt_rx = 0;
    amrex::MultiFab f_eq;
    for (const char* strategy : {"equilibrium", "relax"}) {
        c.strategy = strategy;
        setup(c);
        InputParser params;
        PopGuard pop;
        std::unique_ptr<ISimulation> sim = makeSimulation(params);
        pop.armed = true;
        sim->initialize();
        check(sim->hasEB(), tag, "EB is active");
        check(sim->time() == Real(0) && sim->startStep() == 0, tag, "time and start step untouched");
        if (std::string(strategy) == "equilibrium") {
            mass_eq = fluidMass(*sim, dirt_eq);
            f_eq = copyOf(sim->f(), 0);
        } else {
            mass_rx = fluidMass(*sim, dirt_rx);
            const Real dev = maxAbsDiffAnyLayout(f_eq, sim->f());
            check(dev > 1e-6, tag, "relaxed f differs from the equilibrium seed (forcing + walls)", dev);
            for (int comp = 0; comp < LT::Q; ++comp) {
                check(std::isfinite(sim->f().norm0(comp, 0)), tag, "f stays finite");
            }
            // the relaxed state is a valid start: a few ordinary steps stay finite and conserve fluid mass
            for (int step = 0; step < 10; ++step) { sim->advance(); }
            sim->updateMacroscopic(1, /*phys=*/false);
            Real dirt_after = 0;
            const Real mass_after = fluidMass(*sim, dirt_after);
            amrex::Print() << "    EB mass: advance() x10 after relax changes the fluid mass by "
                           << std::abs(mass_after - mass_rx) / mass_rx << "\n";
            checkLE(std::abs(mass_after - mass_rx) / mass_rx, 1e-7, tag, "fluid mass conserved by advance() after relax");
        }
    }
    check(mass_eq > 0, tag, "fluid mass is positive", mass_eq);
    amrex::Print() << "    EB mass: relaxation changes the fluid mass by " << std::abs(mass_rx - mass_eq) / mass_eq << "\n";
    checkLE(std::abs(mass_rx - mass_eq) / mass_eq, 1e-7, tag, "relaxation conserves fluid mass (Bouzidi tolerance)");
    checkLE(dirt_rx, 0.0, tag, "solid nodes keep rho = u = 0 after relax");
}
#endif

template <typename LT>
void runForLattice(const std::string& lat, const std::vector<int>& n_uniform,
                   const std::vector<int>& n_lid)
{
    amrex::Print() << "\n--- " << lat << " ---\n";
    std::mt19937 rng(20240601);
    testKernels<LT>(lat.c_str(), rng);
    testSimUniform<LT>(lat, n_uniform, 64);
    testSimUniform<LT>(lat, n_uniform, 4);
    testSimLid<LT>(lat, n_lid);
    testSimOpenBC<LT>(lat, n_lid);
    testSimIncompatibleInflow<LT>(lat, n_lid);
    testSimTermination<LT>(lat, n_lid);
    testSimRestart<LT>(lat, n_lid);
}

void addThrowException()
{
    amrex::ParmParse pp("amrex");
    pp.add("throw_exception", 1);
}

} // namespace

int main(int argc, char* argv[])
{
    // amrex::Abort throws instead of killing the process, so abort paths are testable
    amrex::Initialize(argc, argv, &addThrowException);
    {
        amrex::Print() << "\n=== Iterative fixed-velocity initialization (DIM=" << AMREX_SPACEDIM << ") ===\n";
        testPureHelpers();
        testDensityChange();
        testParserValidation();
#if (AMREX_SPACEDIM == 2)
        testPopulationChange();
        runForLattice<D2Q9>("D2Q9", {8, 8}, {8, 8});
#ifdef AMREX_USE_EB
        amrex::Print() << "\n--- EB ---\n";
        testSimEB<D2Q9>("D2Q9", 20, 64);
        testSimEB<D2Q9>("D2Q9", 20, 6);
#endif
#else
        runForLattice<D3Q15>("D3Q15", {6, 6, 6}, {6, 6, 6});
        runForLattice<D3Q19>("D3Q19", {6, 6, 6}, {6, 6, 6});
        runForLattice<D3Q27>("D3Q27", {6, 6, 6}, {6, 6, 6});
#ifdef AMREX_USE_EB
        amrex::Print() << "\n--- EB ---\n";
        testSimEB<D3Q19>("D3Q19", 16, 64);
        testSimEB<D3Q19>("D3Q19", 16, 8);
#endif
#endif
        if (g_failures == 0) {
            amrex::Print() << "\nAll init-relax tests passed.\n";
        } else {
            amrex::Print() << "\n" << g_failures << " init-relax check(s) FAILED.\n";
        }
    }
    amrex::Finalize();
    return g_failures == 0 ? 0 : 1;
}
