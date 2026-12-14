// CollisionMRT.cpp — Explicit instantiations of the fused stream/collide
// kernels for the MRT collision model (kernels in CollisionKernels.H, moment
// bases in MRTBasis.H). Kept apart from Collision.cpp because the MRT kernels
// are the most expensive to compile.

#include "CollisionKernels.H"

namespace muphfasa {

#if (AMREX_SPACEDIM == 2)
MUPHFASA_INST_COLLIDE(D2Q5, MRT)
MUPHFASA_INST_COLLIDE(D2Q9, MRT)
#else
MUPHFASA_INST_COLLIDE(D3Q15, MRT)
MUPHFASA_INST_COLLIDE(D3Q19, MRT)
MUPHFASA_INST_COLLIDE(D3Q27, MRT)
#endif

} // namespace muphfasa
