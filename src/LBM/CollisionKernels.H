// CollisionKernels.H — Per-cell relaxation of each collision model, called by
// the fused stream/collide kernels (Collision.cpp, CollisionMRT.cpp).
//
// CollideCell<CM>::apply<L, Forced>(f, rho, u, F, p, out, i, j, k) receives the
// streamed populations f of one cell with their density and velocity (Guo
// half-force-corrected when Forced) and writes the post-collision populations
// to out(i, j, k, :). With S the Guo source term (no (1 - omega/2) factor) and
// h = f - feq + S/2:
//   BGK : f* = (1 - omega) f + omega feq + (1 - omega/2) S
//   TRT : f* = f + S - omega+ h+ - omega- h-   (h+-: parts even/odd under q -> opposite(q))
//   MRT : f* = f + S - M^-1 S_hat M h          (= feq + S/2 + h', see below)
// TRT with omega+ = omega- and MRT with all rates equal reduce to BGK, and MRT
// with even rows at omega+ / odd rows at omega- reduces to TRT.
// References: Ginzburg, Verhaeghe & d'Humieres, Commun. Comput. Phys. 3, 427
// (2008); Krueger et al., The Lattice Boltzmann Method (2017), ch. 10; Guo,
// Zheng & Shi, PRE 65, 046308 (2002); Seta et al., PRE 89, 023307 (2014).

#ifndef MUPHFASA_COLLISION_KERNELS_H
#define MUPHFASA_COLLISION_KERNELS_H

#include "Collision.H"
#include "Equilibrium.H"
#include "Macroscopic.H"
#include "MRTBasis.H"
#include "Streaming.H"

#include <AMReX_Array4.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_ConstexprFor.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>

namespace muphfasa {

namespace detail {
template <typename LatticeTag>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real feqCell(amrex::Real rho, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u, int n) noexcept
{
#if (AMREX_SPACEDIM == 2)
    return computeEquilibriumCell2D<LatticeTag>(rho, u, n);
#else
    return computeEquilibriumCell3D<LatticeTag>(rho, u, n);
#endif
}
} // namespace detail

template <typename CollisionModel>
struct CollideCell;

// ── BGK ───────────────────────────────────────────────────────────────────
// The per-population loop of the original kernel, unchanged.
template <>
struct CollideCell<BGK>
{
    template <typename LatticeTag, bool Forced>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void apply(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                      amrex::Real rho,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F,
                      CollisionParams<LatticeTag, BGK> const& p,
                      amrex::Array4<amrex::Real> const& out,
                      int i, int j, int k) noexcept
    {
        for (int n = 0; n < LatticeTag::Q; ++n) {
            const amrex::Real feq_n = detail::feqCell<LatticeTag>(rho, u, n);
            if constexpr (Forced) {
                out(i, j, k, n) = BGK::collide(f[n], feq_n, p.omega)
                                + guoForceTerm<LatticeTag>(n, u, F, p.omega);
            } else {
                amrex::ignore_unused(F);
                out(i, j, k, n) = BGK::collide(f[n], feq_n, p.omega);
            }
        }
    }
};

// ── TRT ───────────────────────────────────────────────────────────────────
// Each pair (n, nb = opposite(n)) is relaxed once; n and nb are compile-time
// constants, so f[nb] stays in registers. The even part of S is scaled by
// (1 - omega+/2) and the odd part by (1 - omega-/2) through the h form.
template <>
struct CollideCell<TRT>
{
    template <typename LatticeTag, bool Forced>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void apply(amrex::GpuArray<amrex::Real, LatticeTag::Q> const& f,
                      amrex::Real rho,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F,
                      CollisionParams<LatticeTag, TRT> const& p,
                      amrex::Array4<amrex::Real> const& out,
                      int i, int j, int k) noexcept
    {
        amrex::ignore_unused(F);
        const amrex::Real wp = p.omega_plus;
        const amrex::Real wm = p.omega_minus;
        constexpr amrex::Real half = amrex::Real(0.5);
        amrex::constexpr_for<0, LatticeTag::Q>([&] (auto nn) {
            constexpr int n  = decltype(nn)::value;
            constexpr int nb = LatticeTag::opposite(n);
            if constexpr (nb == n) {
                // rest population: purely even
                amrex::Real s = 0;
                if constexpr (Forced) { s = guoForceTerm<LatticeTag>(n, u, F, amrex::Real(0.0)); }
                const amrex::Real h = f[n] - detail::feqCell<LatticeTag>(rho, u, n) + half * s;
                out(i, j, k, n) = f[n] + s - wp * h;
            } else if constexpr (nb > n) {
                const amrex::Real feq_n  = detail::feqCell<LatticeTag>(rho, u, n);
                const amrex::Real feq_nb = detail::feqCell<LatticeTag>(rho, u, nb);
                amrex::Real s_n = 0, s_nb = 0;
                if constexpr (Forced) {
                    s_n  = guoForceTerm<LatticeTag>(n,  u, F, amrex::Real(0.0));
                    s_nb = guoForceTerm<LatticeTag>(nb, u, F, amrex::Real(0.0));
                }
                const amrex::Real hp = half * (f[n] + f[nb]) - half * (feq_n + feq_nb)
                                     + half * half * (s_n + s_nb);
                const amrex::Real hm = half * (f[n] - f[nb]) - half * (feq_n - feq_nb)
                                     + half * half * (s_n - s_nb);
                out(i, j, k, n)  = f[n]  + s_n  - wp * hp - wm * hm;
                out(i, j, k, nb) = f[nb] + s_nb - wp * hp + wm * hm;
            }
        });
    }
};

// ── MRT ───────────────────────────────────────────────────────────────────
// In-place orthogonal sweep on h = f - feq + S/2 (stored in f): for each non-conserved row r,
//   m = sum_q M(r,q) h_q,   h_q -= M(r,q) sn[r] m      (sn[r] = s_r / |m_r|^2)
// Because the rows are orthogonal, each m is unaffected by the updates of the
// rows before it, so after the sweep h' = h - M^-1 S_hat M h exactly, and
// f* = f + S - (h - h') = feq + S/2 + h'. The conserved rows of M h vanish
// (rho u = j + F/2), so they are skipped. Every M(r,q) is a compile-time
// integer: zeros drop out and +-1 become an add/subtract.
template <>
struct CollideCell<MRT>
{
    template <typename LatticeTag, bool Forced>
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void apply(amrex::GpuArray<amrex::Real, LatticeTag::Q>& f,   // overwritten (scratch)
                      amrex::Real rho,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& u,
                      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F,
                      CollisionParams<LatticeTag, MRT> const& p,
                      amrex::Array4<amrex::Real> const& out,
                      int i, int j, int k) noexcept
    {
        using L = LatticeTag;
        amrex::ignore_unused(F);
        constexpr amrex::Real half = amrex::Real(0.5);

        // h overwrites f in place: one Q-array live, not two
        auto& h = f;
        amrex::constexpr_for<0, L::Q>([&] (auto qq) {
            constexpr int q = decltype(qq)::value;
            h[q] -= detail::feqCell<L>(rho, u, q);
            if constexpr (Forced) { h[q] += half * guoForceTerm<L>(q, u, F, amrex::Real(0.0)); }
        });

        amrex::constexpr_for<0, L::Q>([&] (auto rr) {
            constexpr int r = decltype(rr)::value;
            if constexpr (MRTBasis<L>::kind(r) != MomentClass::Conserved) {
                amrex::Real m = 0;
                amrex::constexpr_for<0, L::Q>([&] (auto qq) {
                    constexpr int q = decltype(qq)::value;
                    constexpr int c = mrt::M<L>(r, q);
                    if constexpr (c == 1)       { m += h[q]; }
                    else if constexpr (c == -1) { m -= h[q]; }
                    else if constexpr (c != 0)  { m += amrex::Real(c) * h[q]; }
                });
                const amrex::Real cr = p.sn[r] * m;
                amrex::constexpr_for<0, L::Q>([&] (auto qq) {
                    constexpr int q = decltype(qq)::value;
                    constexpr int c = mrt::M<L>(r, q);
                    if constexpr (c == 1)       { h[q] -= cr; }
                    else if constexpr (c == -1) { h[q] += cr; }
                    else if constexpr (c != 0)  { h[q] -= amrex::Real(c) * cr; }
                });
            }
        });

        amrex::constexpr_for<0, L::Q>([&] (auto qq) {
            constexpr int q = decltype(qq)::value;
            amrex::Real v = h[q] + detail::feqCell<L>(rho, u, q);
            if constexpr (Forced) { v += half * guoForceTerm<L>(q, u, F, amrex::Real(0.0)); }
            out(i, j, k, q) = v;
        });
    }
};

// ── Fused stream/collide kernels (definitions of the Collision.H templates) ──
// Per cell: pull (stream) the Q populations into scratch, compute rho and u,
// then relax with CollideCell<CollisionModel>. Explicitly instantiated in
// Collision.cpp (BGK, TRT) and CollisionMRT.cpp (MRT).
template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    CollisionParams<LatticeTag, CollisionModel> const& p)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {

        // scratch array
        amrex::GpuArray<amrex::Real, LatticeTag::Q> f;
        // stream f*_in --> f (scratch)
        for (int n=0; n < LatticeTag::Q; ++n){
            f[n] = streamCell<LatticeTag>(fstar_in_arr, i, j, k, n);
        }

        // calc rho
        const amrex::Real rho = computeDensityCell<LatticeTag>(f);

        // calc u 
#if (AMREX_SPACEDIM == 2)
        const auto u = computeVelocityCell2D<LatticeTag>(f, rho);
#else
        const auto u = computeVelocityCell3D<LatticeTag>(f, rho);
#endif

        // relax into fstar_out (F unused in the unforced path)
        const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> F0{};
        CollideCell<CollisionModel>::template apply<LatticeTag, false>(f, rho, u, F0, p,
                                                                       fstar_out_arr, i, j, k);
    });
}

template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    CollisionParams<LatticeTag, CollisionModel> const& p,
                    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {

        // scratch array
        amrex::GpuArray<amrex::Real, LatticeTag::Q> f;
        // stream f*_in --> f (scratch)
        for (int n=0; n < LatticeTag::Q; ++n){
            f[n] = streamCell<LatticeTag>(fstar_in_arr, i, j, k, n);
        }

        // calc rho
        const amrex::Real rho = computeDensityCell<LatticeTag>(f);

        // calc u (half-force corrected, Guo scheme)
#if (AMREX_SPACEDIM == 2)
        const auto u = computeVelocityCell2D<LatticeTag>(f, rho, F);
#else
        const auto u = computeVelocityCell3D<LatticeTag>(f, rho, F);
#endif

        // relax with the Guo force term into fstar_out
        CollideCell<CollisionModel>::template apply<LatticeTag, true>(f, rho, u, F, p,
                                                                      fstar_out_arr, i, j, k);
    });
}

template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       CollisionParams<LatticeTag, CollisionModel> const& p)
{

    BL_PROFILE("pullCollideFusedMF()");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, p);
    }

    // sync for profiling and safety
    amrex::Gpu::streamSynchronize();
}

template <typename LatticeTag, typename CollisionModel>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       CollisionParams<LatticeTag, CollisionModel> const& p,
                       amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& F)
{

    BL_PROFILE("pullCollideFusedMF(forced)");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, p, F);
    }

    // sync for profiling and safety
    amrex::Gpu::streamSynchronize();
}

// Explicit instantiations of the four fused kernels for one (lattice, model) pair.
#define MUPHFASA_INST_COLLIDE(L, CM)                                                             \
    template void pullCollideFusedArr<L, CM>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, \
        amrex::Array4<amrex::Real> const&, CollisionParams<L, CM> const&);                         \
    template void pullCollideFusedArr<L, CM>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, \
        amrex::Array4<amrex::Real> const&, CollisionParams<L, CM> const&,                          \
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);                                      \
    template void pullCollideFusedMF<L, CM>(const amrex::MultiFab&, amrex::MultiFab&,              \
        CollisionParams<L, CM> const&);                                                            \
    template void pullCollideFusedMF<L, CM>(const amrex::MultiFab&, amrex::MultiFab&,              \
        CollisionParams<L, CM> const&, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const&);

} // namespace muphfasa

#endif // MUPHFASA_COLLISION_KERNELS_H
