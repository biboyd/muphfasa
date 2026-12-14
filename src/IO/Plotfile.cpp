// Plotfile.cpp — AMReX plotfile writing.
// Delegates to amrex::WriteSingleLevelPlotfile (or EB_WriteSingleLevelPlotfile
// when an EB is present) which produces output readable by VisIt and Paraview
// via the AMReX BoxLib I/O layer.

#include "Plotfile.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>

#include <iomanip>
#include <sstream>

namespace muphfasa {

void writePlotfile(const std::string&                          file_name,
                   const amrex::Vector<const amrex::MultiFab*>& mfs,
                   const amrex::Vector<std::string>&           var_names,
                   const amrex::Geometry&                      geom,
                   amrex::Real                                 time,
                   int                                         step)
{
    BL_PROFILE("writePlotfile()");

    if (mfs.empty()) {
        amrex::Print() << "Plotfile: nothing to write for " << file_name << "\n";
        return;
    }

    int ncomp_total = 0;
    for (const auto* mf : mfs) { ncomp_total += mf->nComp(); }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ncomp_total == static_cast<int>(var_names.size()),
        "writePlotfile: var_names size does not match total component count");

    amrex::MultiFab plot_mf(mfs[0]->boxArray(), mfs[0]->DistributionMap(), ncomp_total, 0);

    int dcomp = 0;
    for (const auto* mf : mfs) {
        amrex::MultiFab::Copy(plot_mf, *mf, 0, dcomp, mf->nComp(), 0);
        dcomp += mf->nComp();
    }

    amrex::WriteSingleLevelPlotfile(file_name, plot_mf, var_names, geom, time, step);

    amrex::Print() << "Plotfile: wrote " << file_name
                   << "  step=" << step << "  time=" << time << "\n";
}

void writeMacroPlotfile(const std::string&     file_name,
                        const amrex::MultiFab& rho_mf,
                        const amrex::MultiFab& vel_mf,
                        const amrex::Geometry& geom,
                        amrex::Real            time,
                        int                    step)
{
    BL_PROFILE("writeMacroPlotfile()");

    amrex::Vector<std::string> names = {"density", AMREX_D_DECL("vx", "vy", "vz")};

    const amrex::Vector<const amrex::MultiFab*> mfs = {&rho_mf, &vel_mf};
    writePlotfile(file_name, mfs, names, geom, time, step);
}

#ifdef AMREX_USE_EB
void writePlotfile(const std::string&                       file_name,
                   const amrex::Vector<const amrex::MultiFab*>& mfs,
                   const amrex::Vector<std::string>&        var_names,
                   const amrex::Geometry&                   geom,
                   amrex::Real                              time,
                   int                                      step,
                   const amrex::EBFArrayBoxFactory&         eb_factory)
{
    BL_PROFILE("writePlotfile(EB)");

    if (mfs.empty()) {
        amrex::Print() << "Plotfile: nothing to write for " << file_name << "\n";
        return;
    }

    int ncomp_total = 0;
    for (const auto* mf : mfs) { ncomp_total += mf->nComp(); }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ncomp_total == static_cast<int>(var_names.size()),
        "writePlotfile: var_names size does not match total component count");

    // The packed MultiFab must carry the EB factory so that
    // EB_WriteSingleLevelPlotfile can append vfrac from it.
    amrex::MultiFab plot_mf(mfs[0]->boxArray(), mfs[0]->DistributionMap(),
                            ncomp_total, 0, amrex::MFInfo(), eb_factory);

    int dcomp = 0;
    for (const auto* mf : mfs) {
        amrex::MultiFab::Copy(plot_mf, *mf, 0, dcomp, mf->nComp(), 0);
        dcomp += mf->nComp();
    }

    // Appends "vfrac" (1 = regular fluid, 0 = covered solid, (0,1) = cut)
    // as the last component; threshold on vfrac > 0.5 to hide solid.
    amrex::EB_WriteSingleLevelPlotfile(file_name, plot_mf, var_names, geom, time, step);

    amrex::Print() << "Plotfile: wrote " << file_name
                   << "  step=" << step << "  time=" << time << " (with vfrac)\n";
}

void writeMacroPlotfile(const std::string&           file_name,
                        const amrex::MultiFab&       rho_mf,
                        const amrex::MultiFab&       vel_mf,
                        const amrex::Geometry&       geom,
                        amrex::Real                  time,
                        int                          step,
                        const amrex::EBFArrayBoxFactory& eb_factory)
{
    BL_PROFILE("writeMacroPlotfile(EB)");

    amrex::Vector<std::string> names = {"density", AMREX_D_DECL("vx", "vy", "vz")};

    const amrex::Vector<const amrex::MultiFab*> mfs = {&rho_mf, &vel_mf};
    writePlotfile(file_name, mfs, names, geom, time, step, eb_factory);
}
#endif // AMREX_USE_EB

std::string plotfileName(const std::string& prefix, int step)
{
    std::ostringstream ss;
    ss << prefix << std::setw(7) << std::setfill('0') << step;
    return ss.str();
}

} // namespace muphfasa
