// Collision.H — Interface for LBM collision operators.
// Currently supports BGK (Bhatnagar-Gross-Krook) single-relaxation-time.
// Additional models (TRT, MRT, regularised) can be added as new policy types.

#ifndef MUPHFASA_COLLISION_H
#define MUPHFASA_COLLISION_H

#include <AMReX_Array.H>
#include <AMReX_Config.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include "Equilibrium.H"
#include "Macroscopic.H"

#ifdef AMREX_USE_EB
#include <AMReX_EBCellFlag.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_FabArray.H>
#endif

namespace muphfasa {

// ── Guo body-force term ───────────────────────────────────────────────────
// F_i = (1 - omega/2) w_i cs2inv [ c_i.F + cs2inv (c_i.u)(c_i.F) - u.F ]
// (lattice units, dt = 1), added to f_i after relaxation. u is the
// half-force-corrected velocity also used for feq (Guo, Zheng & Shi, PRE 65,
// 046308, 2002). Defined inline here, like the Equilibrium.H cell kernels,
// since always_inline needs the body at every call site.
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real guoForceTermCell2D(int n,
                               amrex::GpuArray<amrex::Real, 2> const& u,
                               amrex::GpuArray<amrex::Real, 2> const& F,
                               amrex::Real omega) noexcept
{
    const amrex::Real cdotF = LatticeTag::cx(n) * F[0] + LatticeTag::cy(n) * F[1];
    const amrex::Real cdotu = LatticeTag::cx(n) * u[0] + LatticeTag::cy(n) * u[1];
    const amrex::Real udotF = u[0] * F[0] + u[1] * F[1];
    return (amrex::Real(1.0) - amrex::Real(0.5) * omega) * LatticeTag::weights(n) * LatticeTag::cs2inv *
           (cdotF + LatticeTag::cs2inv * cdotu * cdotF - udotF);
}

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real guoForceTermCell3D(int n,
                               amrex::GpuArray<amrex::Real, 3> const& u,
                               amrex::GpuArray<amrex::Real, 3> const& F,
                               amrex::Real omega) noexcept
{
    const amrex::Real cdotF = LatticeTag::cx(n) * F[0] + LatticeTag::cy(n) * F[1]
                            + LatticeTag::cz(n) * F[2];
    const amrex::Real cdotu = LatticeTag::cx(n) * u[0] + LatticeTag::cy(n) * u[1]
                            + LatticeTag::cz(n) * u[2];
    const amrex::Real udotF = u[0] * F[0] + u[1] * F[1] + u[2] * F[2];
    return (amrex::Real(1.0) - amrex::Real(0.5) * omega) * LatticeTag::weights(n) * LatticeTag::cs2inv *
           (cdotF + LatticeTag::cs2inv * cdotu * cdotF - udotF);
}


// ── Body-force policies ───────────────────────────────────────────────────
// The fused pull/collide kernels take the force model as a compile-time
// policy, so a force-free run compiles to exactly the force-free code
//   velocity<LT>(f, rho)   hydrodynamic velocity from the streamed populations
//   term<LT>(n, u, omega)  force term added to population n after relaxation
//   kHasTerm               false: the kernels skip term() entirely (if constexpr)
struct NoForce {
    static constexpr bool kHasTerm = false;

    template <typename LatticeTag>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
    velocity(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f, amrex::Real rho) const noexcept
    {
#if (AMREX_SPACEDIM == 2)
        return computeVelocityCell2D<LatticeTag>(f, rho);
#else
        return computeVelocityCell3D<LatticeTag>(f, rho);
#endif
    }

    template <typename LatticeTag>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real term(int, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&, amrex::Real) const noexcept
    {
        return amrex::Real(0.0);
    }
};

// Constant body force F (lattice units), Guo scheme: u = (sum c f + F/2)/rho
// and guoForceTerm added after relaxation.
struct GuoForce {
    static constexpr bool kHasTerm = true;

    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> F;

    template <typename LatticeTag>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
    velocity(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f, amrex::Real rho) const noexcept
    {
#if (AMREX_SPACEDIM == 2)
        return computeVelocityCell2D<LatticeTag>(f, rho, F);
#else
        return computeVelocityCell3D<LatticeTag>(f, rho, F);
#endif
    }

    template <typename LatticeTag>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real term(int n, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u, amrex::Real omega) const noexcept
    {
#if (AMREX_SPACEDIM == 2)
    return guoForceTermCell2D<LatticeTag>(n, u, F, omega);
#else
    return guoForceTermCell3D<LatticeTag>(n, u, F, omega);
#endif

    }
};

// ── Collision model tag types ─────────────────────────────────────────────
struct BGK {
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static amrex::Real collide(const amrex::Real f,
                               const amrex::Real feq,
                               const amrex::Real omega) noexcept
    {                           
        return (1 - omega) * f + omega * feq;
    }
};   // single-relaxation-time
struct TRT {};   // two-relaxation-time     (not yet implemented)
struct MRT {};   // multiple-relaxation-time (not yet implemented)

// ── Collide step of the fused kernels (one cell) ──────────────────────────
// Relaxes the pulled populations f of cell (i,j,k) toward feq(rho, u) with
// CollisionModel, adds the body-force term for the same u (only if
// Force::kHasTerm), and writes the post-collision populations to fout(i,j,k,*).
// pullCollideFusedCell (Collision.cpp) passes the hydrodynamic velocity of f
// (force.velocity); the iterative initialization (Initialization.cpp) a
// prescribed one.
template <typename LatticeTag, typename CollisionModel, typename Force>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void collideCell(int i, int j, int k,
                 amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                 amrex::Real rho,
                 amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                 amrex::Real omega,
                 Force const& force,
                 amrex::Array4<amrex::Real> const& fout_arr) noexcept
{
    for (int n = 0; n < LatticeTag::Q; ++n) {
        const amrex::Real feq_n = computeEquilibriumCell<LatticeTag>(rho, u, n);
        amrex::Real fstar_n = CollisionModel::collide(f[n], feq_n, omega);
        if constexpr (Force::kHasTerm) {
            fstar_n += force.template term<LatticeTag>(n, u, omega);
        }
        fout_arr(i, j, k, n) = fstar_n;
    }
}

// ── Array-level collision (host-side) ─────────────────────────────────
// Per-tile kernel fused stream/collide: pulls (streams)
// then computes rho, u, and f^eq per cell and immediately
// relaxes f toward it into fstar_out_arr. rho/u/feq are local per-cell scratch,
// `Force` is a body-force policy (NoForce or GuoForce, above): 
// it sets the velocity used for feq and the force term added
// after relaxation.
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Real omega,
                    Force const& force);

// ── MultiFab-level collision (host-side) ─────────────────────────────────
// Full stream/collision step: Pulls from f then collides
// w/ fused rho/u/feq/fstar computation in one MFIter pass, e.g.
//   pullCollideFusedMF<LT, BGK>(fin, fout, omega, NoForce{});
//   pullCollideFusedMF<LT, BGK>(fin, fout, omega, GuoForce{F});   // F in lattice units
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedMF(const amrex::MultiFab& fin_mf,
                       amrex::MultiFab& fout_mf,
                       amrex::Real omega,
                       Force const& force);

#ifdef AMREX_USE_EB
// EB variants of the fused kernels. `type` is the factory's EBCellFlag Array4:
// covered cells are solid nodes and are skipped, regular cells are fluid, and
// singlevalued cells are solid iff vfrac <= 1/2 (ebIsSolidNode, EBClassify.H). Solid cells of
// fout are not written by these kernels.
//
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Array4<amrex::EBCellFlag const> const& type,
                    amrex::Array4<amrex::Real const> const& vfrac,
                    amrex::Real omega,
                    Force const& force);

template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedMF(const amrex::MultiFab& fin_mf,
                       amrex::MultiFab& fout_mf,
                       const amrex::EBFArrayBoxFactory& factory,
                       amrex::Real omega,
                       Force const& force);
#endif // AMREX_USE_EB

} // namespace muphfasa

#endif // MUPHFASA_COLLISION_H
