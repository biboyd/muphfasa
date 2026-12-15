// Macroscopic.H — Interfaces for computing macroscopic fluid variables.
// Derives density (rho) and velocity (u) from the distribution function f
// by taking zeroth and first moments over the discrete velocity set.
// Only two kernels contain real math: the GpuArray density and the GpuArray
// velocity (plus its forced variant). Every other overload loads through them
// so there is no duplicated moment code.

#ifndef MUPHFASA_MACROSCOPIC_H
#define MUPHFASA_MACROSCOPIC_H

#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include "LatticeDescriptor.H"

namespace muphfasa {

// ── Helpers for loading Array4 data into registers via GpuArrays ──────────
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> loadVelocityCell(amrex::Array4<const amrex::Real> const& vel_arr,
                                                              int i, int j, int k) noexcept
{
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> u{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { u[d] = vel_arr(i, j, k, d); }
    return u;
}

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, LatticeTag::Q> loadPopulationsCell(amrex::Array4<const amrex::Real> const& f_arr,
                                                              int i, int j, int k) noexcept
{
    amrex::GpuArray<amrex::Real, LatticeTag::Q> f{};
    for (int n = 0; n < LatticeTag::Q; ++n) { f[n] = f_arr(i, j, k, n); }
    return f;
}

// ── Single-cell kernels — the only places with real math ───────────────────

// rho = sum_q f_q — GpuArray overload is the core kernel
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real computeDensityCell(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f) noexcept
{
    amrex::Real rho = 0.;
    for (int n = 0; n < LatticeTag::Q; ++n) { rho += f[n]; }
    return rho;
}

// Array4 overload delegates to the GpuArray core via loading
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real computeDensityCell(amrex::Array4<const amrex::Real> const& f_arr,
                               int i, int j, int k) noexcept
{
    const auto f = loadPopulationsCell<LatticeTag>(f_arr, i, j, k);
    return computeDensityCell<LatticeTag>(f);
}

// u = (1/rho) * sum_q c_q f_q — GpuArray overload is the core kernel
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> computeVelocityCell(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                                                       const amrex::Real rho) noexcept
{
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> u{};
    for (int n = 0; n < LatticeTag::Q; ++n) {
        const amrex::IntVect c = LatticeTag::c(n);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { u[d] += c[d] * f[n]; }
    }
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { u[d] /= rho; }
    return u;
}

// Forced variant — the second core kernel
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> computeVelocityCell(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                                                       const amrex::Real rho,
                                                       amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F) noexcept
{
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> u{};
    for (int n = 0; n < LatticeTag::Q; ++n) {
        const amrex::IntVect c = LatticeTag::c(n);
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { u[d] += c[d] * f[n]; }
    }
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { u[d] = (u[d] + amrex::Real(0.5) * F[d]) / rho; }
    return u;
}

// Array4 wrappers delegate to the GpuArray cores via loading
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> computeVelocityCell(amrex::Array4<const amrex::Real> const& f_arr,
                                                       const amrex::Real rho,
                                                       int i, int j, int k) noexcept
{
    const auto f = loadPopulationsCell<LatticeTag>(f_arr, i, j, k);
    return computeVelocityCell<LatticeTag>(f, rho);
}

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> computeVelocityCell(amrex::Array4<const amrex::Real> const& f_arr,
                                                       const amrex::Real rho,
                                                       int i, int j, int k,
                                                       amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F) noexcept
{
    const auto f = loadPopulationsCell<LatticeTag>(f_arr, i, j, k);
    return computeVelocityCell<LatticeTag>(f, rho, F);
}

// ── Array4 writers — defined in Macroscopic.cpp, not inline ───────────────
// These are the only functions that write into an Array4 velocity field;
// they forward to the GpuArray cores above.
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void computeVelocityCell(amrex::Array4<const amrex::Real> const& f_arr,
                         const amrex::Real rho,
                         amrex::Array4<amrex::Real> const& vel_arr,
                         int i, int j, int k) noexcept;

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void computeVelocityCell(amrex::Array4<const amrex::Real> const& f_arr,
                         const amrex::Real rho,
                         amrex::Array4<amrex::Real> const& vel_arr,
                         int i, int j, int k,
                         amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F) noexcept;

template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void computeVelocityCell(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                         const amrex::Real rho,
                         amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& vel_vec) noexcept;

// ── Array-level moment kernels ─────────────────────────────────────────────
template <typename LatticeTag>
void computeDensity(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& f_arr,
                    amrex::Array4<amrex::Real> const& rho_arr);

template <typename LatticeTag>
void computeVelocity(const amrex::Box& box,
                     amrex::Array4<const amrex::Real> const& f_arr,
                     amrex::Array4<const amrex::Real> const& rho_arr,
                     amrex::Array4<amrex::Real> const& vel_arr);

template <typename LatticeTag>
void computeVelocity(const amrex::Box& box,
                     amrex::Array4<const amrex::Real> const& f_arr,
                     amrex::Array4<const amrex::Real> const& rho_arr,
                     amrex::Array4<amrex::Real> const& vel_arr,
                     amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F);

// ── MultiFab-level helpers (host-side) ───────────────────────────────────
template <typename LatticeTag>
void computeMacroscopic(const amrex::MultiFab& f_mf,
                        amrex::MultiFab&       rho_mf,
                        amrex::MultiFab&       vel_mf);

template <typename LatticeTag>
void computeMacroscopic(const amrex::MultiFab& f_mf,
                        amrex::MultiFab&       rho_mf,
                        amrex::MultiFab&       vel_mf,
                        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F);

void initVelCorrection(const amrex::MultiFab& rho_mf, 
                       amrex::MultiFab& vel_mf, 
                       amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F);

} // namespace muphfasa

#endif // MUPHFASA_MACROSCOPIC_H
