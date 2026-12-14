// Collision.cpp — Explicit instantiations of the fused stream/collide kernels
// for the BGK and TRT collision models (kernels in CollisionKernels.H,
// per-cell relaxation in Collision.H). MRT is instantiated in CollisionMRT.cpp.

#include "CollisionKernels.H"

namespace muphfasa {

// Dimension-matched only: a 2D build only has D2Q5/D2Q9, a 3D build the D3Q lattices.
#if (AMREX_SPACEDIM == 2)
MUPHFASA_INST_COLLIDE(D2Q5, BGK)
MUPHFASA_INST_COLLIDE(D2Q9, BGK)
MUPHFASA_INST_COLLIDE(D2Q5, TRT)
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
