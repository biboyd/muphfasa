// Plotfile.H — Interface for writing AMReX plotfiles.
// Exports macroscopic fields (density, velocity, pressure, vorticity, …) in
// AMReX / VisIt / Paraview HDF5 or native plotfile format for post-processing.
// Distribution functions are not typically written to plotfiles; use
// Checkpoint.H if you need to save f directly.

#ifndef MUPHFASA_PLOTFILE_H
#define MUPHFASA_PLOTFILE_H

#include <AMReX_Config.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <string>
#include <vector>

#ifdef AMREX_USE_EB
#include <AMReX_EBFabFactory.H>
#endif

namespace muphfasa {

// Write a plotfile containing the supplied list of named MultiFabs.
// file_name  : output directory / file (e.g. "plt00100")
// mfs        : fields to write (all must share the same BoxArray / DM)
// var_names  : one name per component across all mfs (must total ncomp)
// geom       : domain geometry
// time       : simulation time (lattice or physical; recorded in the header)
// step       : time-step index (recorded in the header)
void writePlotfile(const std::string&                  file_name,
                   const amrex::Vector<const amrex::MultiFab*>& mfs,
                   const amrex::Vector<std::string>&   var_names,
                   const amrex::Geometry&              geom,
                   amrex::Real                         time,
                   int                                 step);

// Convenience overload: write rho_mf (1 comp) and vel_mf (D comps) with
// default variable names ("density", "vx", "vy"[, "vz"]).
void writeMacroPlotfile(const std::string&     file_name,
                        const amrex::MultiFab& rho_mf,
                        const amrex::MultiFab& vel_mf,
                        const amrex::Geometry& geom,
                        amrex::Real            time,
                        int                    step);

#ifdef AMREX_USE_EB
// EB-aware variants: the output also contains the volume fraction "vfrac"
// (1 in regular fluid cells, 0 in covered solid cells, (0,1) in cut cells),
// written via amrex::EB_WriteSingleLevelPlotfile. Pass the factory that was
// used to build the EB (GeometryHandler::EBFactory()). In VisIt/Paraview
// and in Ascent threshold on vfrac > 0.5 to hide the solid.
void writePlotfile(const std::string&                  file_name,
                   const amrex::Vector<const amrex::MultiFab*>& mfs,
                   const amrex::Vector<std::string>&   var_names,
                   const amrex::Geometry&              geom,
                   amrex::Real                         time,
                   int                                 step,
                   const amrex::EBFArrayBoxFactory&    eb_factory);

void writeMacroPlotfile(const std::string&           file_name,
                        const amrex::MultiFab&       rho_mf,
                        const amrex::MultiFab&       vel_mf,
                        const amrex::Geometry&       geom,
                        amrex::Real                  time,
                        int                          step,
                        const amrex::EBFArrayBoxFactory& eb_factory);
#endif

// Build a plotfile directory name from a prefix and step index.
// e.g. plotfileName("plt", 100) -> "plt00100"
std::string plotfileName(const std::string& prefix, int step);

} // namespace muphfasa

#endif // MUPHFASA_PLOTFILE_H
