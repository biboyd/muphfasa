// Streaming.H — Interface for the LBM streaming (propagation) step.
// Shifts each distribution f_q by one lattice site in the direction c_q.
// Requires ghost-cell-filled MultiFabs; the caller is responsible for
// calling FillBoundary / FillPatch before streaming.

#ifndef MUPHFASA_STREAMING_H
#define MUPHFASA_STREAMING_H

#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

namespace muphfasa {

// ── single-cell kernel ─────────────────────────────────────────────────
// Returns f_in at the upstream node for direction n: f_in(x - c_n, n).
// Callable directly from GPU device code without an AMReX ParallelFor
// context (e.g. from unit tests on host).
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real streamPop(amrex::Array4<const amrex::Real> const& f_in_arr,
                       int i, int j, int k, int n) noexcept
{
    const amrex::IntVect iv{AMREX_D_DECL(i, j, k)};
    const amrex::IntVect cn = LatticeTag::c(n);
    return f_in_arr(iv - cn, n);
}

// All Q populations pulled into cell (i,j,k), f[n] = f_in(x - c_n, n), as per-cell
// scratch for the fused pull/collide kernels (Collision.cpp, Initialization.cpp).
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::GpuArray<amrex::Real, LatticeTag::Q> pullCell(amrex::Array4<const amrex::Real> const& f_in_arr,
                                                     int i, int j, int k) noexcept
{
    amrex::GpuArray<amrex::Real, LatticeTag::Q> f;
    for (int n = 0; n < LatticeTag::Q; ++n) {
        f[n] = streamPop<LatticeTag>(f_in_arr, i, j, k, n);
    }
    return f;
}

// simple exact streaming in a ParallelFor
template <typename LatticeTag>
void streamArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& f_in_arr,
                    amrex::Array4<amrex::Real> const& f_out_arr);

// Perform the streaming step: f_out(x) <- f_in(x - c_q) for each q.
// f_in  must have at least one layer of valid ghost cells filled.
// f_out may alias f_in only if an intermediate buffer is used internally.
template <typename LatticeTag>
void streamMF(const amrex::MultiFab& f_in,
            amrex::MultiFab&       f_out,
            const amrex::Geometry& geom);

} // namespace muphfasa

#endif // MUPHFASA_STREAMING_H
