// Collision.cpp — Explicit instantiations of the fused stream/collide kernels
// for the BGK and TRT collision models (the kernels and per-cell relaxation
// are in CollisionKernels.H). MRT is instantiated in CollisionMRT.cpp.

#include "CollisionKernels.H"
#include "LatticeDescriptor.H"

namespace muphfasa {

// Dimension-matched only: the kernels branch on AMREX_SPACEDIM.
#if (AMREX_SPACEDIM == 2)
MUPHFASA_INST_COLLIDE(D2Q9, BGK)
MUPHFASA_INST_COLLIDE(D2Q9, TRT)
#else
MUPHFASA_INST_COLLIDE(D3Q15, BGK)
MUPHFASA_INST_COLLIDE(D3Q19, BGK)
MUPHFASA_INST_COLLIDE(D3Q27, BGK)
MUPHFASA_INST_COLLIDE(D3Q15, TRT)
MUPHFASA_INST_COLLIDE(D3Q19, TRT)
MUPHFASA_INST_COLLIDE(D3Q27, TRT)
#endif

} // namespace muphfasa
