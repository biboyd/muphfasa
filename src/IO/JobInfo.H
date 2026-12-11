// JobInfo.H — Writes a job_info file into each plotfile / checkpoint directory,
// in the style of Castro and MAESTROeX: what the plotfile Header does not
// record (lattice, collision model and its rates, derived lattice units, the
// muphfasa / AMReX versions and git refs, build flags, the grid and boundary
// conditions, and the input parameters the user set).
//
// The format is readable by yt: lines "key = value" become ds.parameters, the
// file mentions AMReX so yt uses its AMReXDataset class, and
// "Prob.lo_bc = 1 0 ..." gives yt the per-axis periodicity (1 = periodic).
//
// Usage: main() calls recordCommandLine() before amrex::Initialize and
// captureUserInputs() from Initialize's ParmParse hook (the table then holds
// only the inputs file and command-line entries, not AMReX's defaults); the
// simulation calls write() after each plotfile / checkpoint.

#ifndef MUPHFASA_JOB_INFO_H
#define MUPHFASA_JOB_INFO_H

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_REAL.H>

#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace muphfasa::jobinfo {

// Record the command line and the start time. Call before amrex::Initialize.
void recordCommandLine(int argc, char** argv);

// Snapshot the ParmParse table (the user's inputs). Call from the function
// passed to amrex::Initialize, which runs before AMReX adds its own entries.
void captureUserInputs();

// True if `key` (e.g. "lbm.collision_model") was set by the user. Unknown
// (false) if captureUserInputs() was not called.
bool userSet(const std::string& key);

struct RunInfo {
    std::string kind = "Plotfile";                 // "Plotfile" | "Checkpoint"
    int step = 0;
    amrex::Real time_phys = 0;                     // [s]
    amrex::Real io_time = -1;                      // [s] time to write the data, < 0: unknown
    std::string restart_from;                      // amr.restart, empty for a fresh start
    std::string lattice;                           // e.g. "D3Q19"
    std::string collision;                         // "BGK" | "TRT" | "MRT"
    std::vector<std::pair<std::string, std::string>> model;   // collision.* and derived.* entries
    std::array<std::string, 2 * AMREX_SPACEDIM> bc_names;     // [xlo, xhi, ylo, yhi, zlo, zhi]
    const amrex::Geometry* geom = nullptr;
    const amrex::BoxArray* ba = nullptr;
};

// Write <dir>/job_info (IO rank only; no MPI communication).
void write(const std::string& dir, const RunInfo& info);

// The "key = value" entries of <dir>/job_info, with "[*] " markers stripped
// (empty if the file does not exist). Used to compare a restart's inputs with
// the checkpoint's.
std::map<std::string, std::string> readParams(const std::string& dir);

} // namespace muphfasa::jobinfo

#endif // MUPHFASA_JOB_INFO_H
