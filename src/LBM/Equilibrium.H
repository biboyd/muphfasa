// Equilibrium.H — Interface for the Maxwell-Boltzmann equilibrium distribution.
// Computes f^eq_q(rho, u) using the standard second-order expansion of the
// Maxwell-Boltzmann distribution, valid at low Mach number.
// Per-cell functions are AMREX_GPU_HOST_DEVICE callable.

#ifndef MUPHFASA_EQUILIBRIUM_H
#define MUPHFASA_EQUILIBRIUM_H

#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include "LatticeDescriptor.H"

namespace muphfasa {

// ── single-cell kernel ─────────────────────────────────────────────────
// Returns f^eq for a single (cell, direction n) pair given rho and u.
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real computeEquilibriumCell(const amrex::Real rho,
                                   amrex::Array4<amrex::Real const> const& vel,
                                   int i, int j, int k, int n) noexcept;

// GpuArray-based variant: u passed as local scratch instead of an Array4
// lookup. Used by fused kernels with no vel MultiFab. Defined inline here
// since always_inline needs the body visible at every call site.
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real computeEquilibriumCell(const amrex::Real rho,
                                   amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                                   int n) noexcept
{
    amrex::Real u_sq = 0.;
    amrex::Real cdotu = 0.;
    const amrex::IntVect c = LatticeTag::c(n);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        u_sq += u[d] * u[d];
        cdotu += c[d] * u[d];
    }
    return LatticeTag::weights(n) * rho *
           (amrex::Real(1.0) + LatticeTag::cs2inv * cdotu
              + amrex::Real(0.5) * LatticeTag::cs2inv * LatticeTag::cs2inv * cdotu * cdotu
              - amrex::Real(0.5) * LatticeTag::cs2inv * u_sq);
}

// ── array-level kernel ─────────────────────────────────────────────────
// Fills feq_arr for all velocity directions given rho and u arrays.
template <typename LatticeTag>
void computeEquilibrium(const amrex::Box& box,
                               amrex::Array4<amrex::Real const> const& rho,
                               amrex::Array4<amrex::Real const> const& vel,
                               amrex::Array4<amrex::Real> const& feq_arr);

// ── MultiFab-level helpers (host-side) ───────────────────────────────────
// Fills feq_mf (Q components) over all valid cells using rho_mf and vel_mf.
template <typename LatticeTag>
void computeEquilibriumMF(const amrex::MultiFab& rho_mf,
                           const amrex::MultiFab& vel_mf,
                           amrex::MultiFab&       feq_mf);

} // namespace muphfasa

#endif // MUPHFASA_EQUILIBRIUM_H
