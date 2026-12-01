// Collision.cpp — Implementations of LBM collision operators.
// Currently only BGK is active; the TRT and MRT stubs are placeholders
// for future extension.

#include "Collision.H"
#include "Streaming.H"
#include "Equilibrium.H"
#include "LatticeDescriptor.H"
#include "Macroscopic.H"

#ifdef AMREX_USE_EB
#include "Geometry/EBClassify.H"
#include "Geometry/GeometryHandler.H"
#endif

#include <AMReX_BLProfiler.H>
#include <AMReX_GpuLaunch.H>

namespace muphfasa {

// ── pullCollideFused cell kernel ──────────────────────────────────────────
// Pull (stream) one cell then fuse rho/u/feq into per-cell scratch (no
// intermediate MultiFabs). Shared by the plain and the EB array kernels.
// `Force` (NoForce / GuoForce, Collision.H) supplies the velocity used for feq
// and, when Force::kHasTerm, the force term added after relaxation; for
// NoForce the term is not even compiled
template <typename LatticeTag, typename CollisionModel, typename Force>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void pullCollideFusedCell(int i, int j, int k,
                          amrex::Array4<const amrex::Real> const& fstar_in_arr,
                          amrex::Array4<amrex::Real> const& fstar_out_arr,
                          amrex::Real omega,
                          Force const& force) noexcept
{
    // scratch array
    amrex::GpuArray<amrex::Real, LatticeTag::Q> f;
    // stream f*_in --> f (scratch)
    for (int n=0; n < LatticeTag::Q; ++n){
        f[n] = streamCell<LatticeTag>(fstar_in_arr, i, j, k, n);
    }

    // calc rho
    const amrex::Real rho = computeDensityCell<LatticeTag>(f);

    // calc u (half-force corrected for GuoForce)
    const auto u = force.template velocity<LatticeTag>(f, rho);

    // calc fstar for each comp
    for (int n = 0; n < LatticeTag::Q; ++n) {
#if (AMREX_SPACEDIM == 2)
        const amrex::Real feq_n = computeEquilibriumCell2D<LatticeTag>(rho, u, n);
#else
        const amrex::Real feq_n = computeEquilibriumCell3D<LatticeTag>(rho, u, n);
#endif
        amrex::Real fstar_n = CollisionModel::collide(f[n], feq_n, omega);
        if constexpr (Force::kHasTerm) {
            fstar_n += force.template term<LatticeTag>(n, u, omega);
        }
        fstar_out_arr(i, j, k, n) = fstar_n;
    }
}

// ── pullCollideFusedArr (per-tile kernel) ──────────────────────────────────────
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Real omega,
                    Force const& force)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        pullCollideFusedCell<LatticeTag, CollisionModel>(i, j, k, fstar_in_arr, fstar_out_arr, omega, force);
    });
}

#ifdef AMREX_USE_EB
// EB variant: solid (covered, or cut with vfrac <= 1/2) cells are skipped.
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedArr(const amrex::Box& box,
                    amrex::Array4<const amrex::Real> const& fstar_in_arr,
                    amrex::Array4<amrex::Real> const& fstar_out_arr,
                    amrex::Array4<amrex::EBCellFlag const> const& type,
                    amrex::Array4<amrex::Real const> const& vfrac,
                    amrex::Real omega,
                    Force const& force)
{
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (type(i, j, k).isCovered()) { return; }
        else if (type(i, j, k).isSingleValued() && ebIsSolid(vfrac(i,j,k))) { return; }
        pullCollideFusedCell<LatticeTag, CollisionModel>(i, j, k, fstar_in_arr, fstar_out_arr, omega, force);
    });
}
#endif // AMREX_USE_EB

// ── MultiFab-level Pull - Full Collide dispatch ──────────────────────────────────
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       amrex::Real            omega,
                       Force const& force)
{

    BL_PROFILE(Force::kHasTerm ? "pullCollideFusedMF(forced)" : "pullCollideFusedMF()");

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();

        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, omega, force);
    }

    // sync for profiling and safety
    amrex::Gpu::streamSynchronize();
}

#ifdef AMREX_USE_EB
// ── MultiFab-level Pull - Full Collide dispatch, EB (skips solid cells) ────────
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFusedMF(const amrex::MultiFab&       fin_mf,
                       amrex::MultiFab& fout_mf,
                       const amrex::EBFArrayBoxFactory& factory,
                       amrex::Real            omega,
                       Force const& force)
{
    BL_PROFILE(Force::kHasTerm ? "pullCollideFusedMF(EB, forced)" : "pullCollideFusedMF(EB)");

    auto const& type = factory.getMultiEBCellFlagFab();
    auto const& volfrac = factory.getVolFrac();

    #ifdef AMREX_USE_OMP
    #pragma omp parallel
    #endif
    for (amrex::MFIter mfi(fin_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box tileBox = mfi.tilebox();
        amrex::Array4<amrex::Real const> const& fstar_in_arr = fin_mf[mfi].const_array();
        amrex::Array4<amrex::Real> const& fstar_out_arr = fout_mf[mfi].array();

        amrex::FabType fabtype = type[mfi].getType(tileBox);
        if (fabtype == amrex::FabType::regular){
            pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, omega, force);
        }
        else if (fabtype == amrex::FabType::singlevalued){
            amrex::Array4<amrex::EBCellFlag const> const& tp = type.const_array(mfi);
            amrex::Array4<amrex::Real const> const& vfrac = volfrac.const_array(mfi);

            pullCollideFusedArr<LatticeTag, CollisionModel>(tileBox, fstar_in_arr, fstar_out_arr, tp, vfrac, omega, force);
        }
        else if (fabtype == amrex::FabType::covered){
            continue;
        }
        else {
            amrex::Abort("Fabtype is either unknown or multivalued. If multivalued, resolution should be increased.");
        }
    }
    amrex::Gpu::streamSynchronize();
}
#endif // AMREX_USE_EB

// ── Explicit instantiations ──────────────────────────────────────────────
// One macro per (lattice, force policy). The EB versions are separate macros
// because an #ifdef cannot appear inside a macro body. Only BGK is instantiated
// for now, since TRT/MRT (Collision.H) don't yet implement collide().
#define MUPHFASA_INSTANTIATE_PULL_COLLIDE(LAT, FORCE) \
template void pullCollideFusedArr<LAT,BGK,FORCE>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Real, FORCE const&); \
template void pullCollideFusedMF<LAT,BGK,FORCE>(const amrex::MultiFab&, amrex::MultiFab&, amrex::Real, FORCE const&);

#ifdef AMREX_USE_EB
#define MUPHFASA_INSTANTIATE_PULL_COLLIDE_EB(LAT, FORCE) \
template void pullCollideFusedArr<LAT,BGK,FORCE>(const amrex::Box&, amrex::Array4<const amrex::Real> const&, amrex::Array4<amrex::Real> const&, amrex::Array4<amrex::EBCellFlag const> const&, amrex::Array4<const amrex::Real> const&, amrex::Real, FORCE const&); \
template void pullCollideFusedMF<LAT,BGK,FORCE>(const amrex::MultiFab&, amrex::MultiFab&, const amrex::EBFArrayBoxFactory&, amrex::Real, FORCE const&);

#define MUPHFASA_INSTANTIATE_PULL_COLLIDE_LATTICE(LAT) \
MUPHFASA_INSTANTIATE_PULL_COLLIDE(LAT, NoForce) \
MUPHFASA_INSTANTIATE_PULL_COLLIDE(LAT, GuoForce) \
MUPHFASA_INSTANTIATE_PULL_COLLIDE_EB(LAT, NoForce) \
MUPHFASA_INSTANTIATE_PULL_COLLIDE_EB(LAT, GuoForce)
#else
#define MUPHFASA_INSTANTIATE_PULL_COLLIDE_LATTICE(LAT) \
MUPHFASA_INSTANTIATE_PULL_COLLIDE(LAT, NoForce) \
MUPHFASA_INSTANTIATE_PULL_COLLIDE(LAT, GuoForce)
#endif

// Dimension-matched only: a 2D build only has D2Q9, a 3D build the D3Q lattices.
#if (AMREX_SPACEDIM == 2)
MUPHFASA_INSTANTIATE_PULL_COLLIDE_LATTICE(D2Q9)
#else
MUPHFASA_INSTANTIATE_PULL_COLLIDE_LATTICE(D3Q15)
MUPHFASA_INSTANTIATE_PULL_COLLIDE_LATTICE(D3Q19)
MUPHFASA_INSTANTIATE_PULL_COLLIDE_LATTICE(D3Q27)
#endif

#undef MUPHFASA_INSTANTIATE_PULL_COLLIDE_LATTICE
#undef MUPHFASA_INSTANTIATE_PULL_COLLIDE_EB
#undef MUPHFASA_INSTANTIATE_PULL_COLLIDE

} // namespace muphfasa
