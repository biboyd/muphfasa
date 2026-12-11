// JobInfo.cpp — job_info writer (see JobInfo.H).

#include "JobInfo.H"

#include "Version.H"

#include <AMReX.H>
#include <AMReX_OpenMP.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#ifdef AMREX_USE_GPU
#include <AMReX_GpuDevice.H>
#endif
#ifdef MUPHFASA_HAVE_BUILDINFO
#include <AMReX_buildInfo.H>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace muphfasa::jobinfo {

namespace {

std::string g_command_line;
std::string g_inputs_file;
std::chrono::steady_clock::time_point g_start = std::chrono::steady_clock::now();
bool g_captured = false;
std::set<std::string> g_user_keys;
std::string g_user_table;

const std::string kRule(78, '=');

void section(std::ostream& os, const std::string& title)
{
    os << "\n" << kRule << "\n " << title << "\n" << kRule << "\n";
}

std::string yesno(bool b) { return b ? "yes" : "no"; }

} // namespace

void recordCommandLine(int argc, char** argv)
{
    g_start = std::chrono::steady_clock::now();
    g_command_line.clear();
    for (int i = 0; i < argc; ++i) {
        g_command_line += (i ? " " : "") + std::string(argv[i]);
    }
    // Same rule as amrex::Initialize: argv[1] is the inputs file unless it is a key=value pair.
    g_inputs_file = (argc > 1 && std::string(argv[1]).find('=') == std::string::npos) ? argv[1] : "";
}

void captureUserInputs()
{
    g_user_keys = amrex::ParmParse::getEntries();
    std::ostringstream os;
    amrex::ParmParse::prettyPrintTable(os);
    g_user_table = os.str();
    g_captured = true;
}

bool userSet(const std::string& key)
{
    return g_user_keys.count(key) > 0;
}

void write(const std::string& dir, const RunInfo& info)
{
    if (!amrex::ParallelDescriptor::IOProcessor()) { return; }

    std::ostringstream os;
    os.precision(10);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();

    section(os, "muphfasa Job Information");
    os << "inputs file: " << (g_inputs_file.empty() ? "(none)" : g_inputs_file) << "\n";
    os << "command line: " << g_command_line << "\n";
    os << "number of MPI processes: " << amrex::ParallelDescriptor::NProcs() << "\n";
#ifdef AMREX_USE_OMP
    os << "number of threads: " << amrex::OpenMP::get_max_threads() << "\n";
#endif
    os << "wall time since start (s): " << wall << "\n";
    os << "restart from: " << (info.restart_from.empty() ? "(fresh start)" : info.restart_from) << "\n";

    section(os, info.kind + " Information");
    {
        const std::time_t now = std::time(nullptr);
        char buf[64];
        std::strftime(buf, sizeof(buf), "%a %b %d %H:%M:%S %Y", std::localtime(&now));
        os << "output date / time: " << buf << "\n";
    }
    std::error_code ec;
    os << "output dir: " << std::filesystem::current_path(ec).string() << "\n";
    os << "directory: " << dir << "\n";
    os << "step: " << info.step << "\n";
    os << "time (s): " << info.time_phys << "\n";
    if (info.io_time >= 0) { os << "I/O time (s): " << info.io_time << "\n"; }

    section(os, "Build Information");
    os << "muphfasa version: " << MUPHFASA_VERSION_STRING << "\n";
#ifdef MUPHFASA_HAVE_BUILDINFO
    os << "build date:    " << amrex::buildInfoGetBuildDate() << "\n";
    os << "build machine: " << amrex::buildInfoGetBuildMachine() << "\n";
    os << "build dir:     " << amrex::buildInfoGetBuildDir() << "\n";
    os << "AMReX dir:     " << amrex::buildInfoGetAMReXDir() << "\n";
    os << "COMP:          " << amrex::buildInfoGetComp() << "\n";
    os << "COMP version:  " << amrex::buildInfoGetCompVersion() << "\n";
    os << "C++ compiler:  " << amrex::buildInfoGetCXXName() << "\n";
    os << "C++ flags:     " << amrex::buildInfoGetCXXFlags() << "\n";
    os << "Link flags:    " << amrex::buildInfoGetLinkFlags() << "\n";
    os << "Libraries:     " << amrex::buildInfoGetLibraries() << "\n";
    os << "muphfasa git describe: " << amrex::buildInfoGetGitHash(1) << "\n";
    os << "AMReX    git describe: " << amrex::buildInfoGetGitHash(2) << "\n";
#else
    os << "build information: unavailable (built without AMReX buildInfo)\n";
#endif
    os << "AMReX version: " << amrex::Version() << "\n";
#ifdef AMREX_USE_FLOAT
    const char* precision = "single";
#else
    const char* precision = "double";
#endif
#if defined(AMREX_USE_CUDA)
    const char* gpu = "CUDA";
#elif defined(AMREX_USE_HIP)
    const char* gpu = "HIP";
#elif defined(AMREX_USE_SYCL)
    const char* gpu = "SYCL";
#else
    const char* gpu = "none";
#endif
#ifdef AMREX_USE_MPI
    const bool mpi = true;
#else
    const bool mpi = false;
#endif
#ifdef AMREX_USE_OMP
    const bool omp = true;
#else
    const bool omp = false;
#endif
#ifdef AMREX_USE_EB
    const bool eb = true;
#else
    const bool eb = false;
#endif
#ifdef AMREX_USE_ASCENT
    const bool ascent = true;
#else
    const bool ascent = false;
#endif
    os << "DIM: " << AMREX_SPACEDIM << "   precision: " << precision << "   MPI: " << yesno(mpi)
       << "   OMP: " << yesno(omp) << "   GPU backend: " << gpu << "   EB: " << yesno(eb)
       << "   Ascent: " << yesno(ascent) << "\n";
#ifdef AMREX_USE_GPU
    os << "GPU model name: " << amrex::Gpu::Device::deviceName() << "\n";
    os << "number of GPUs used: " << amrex::Gpu::Device::numDevicesUsed() << "\n";
#endif

    section(os, "Grid Information");
    static const char* face[] = {"-x", "+x", "-y", "+y", "-z", "+z"};
    if (info.geom != nullptr) {
        const amrex::Box& domain = info.geom->Domain();
        os << " level: 0\n";
        if (info.ba != nullptr) { os << "   number of boxes: " << info.ba->size() << "\n"; }
        os << "   maximum zones:  ";
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { os << " " << domain.length(d); }
        os << "\n";
    }
    os << " Boundary conditions\n";
    for (int i = 0; i < 2 * AMREX_SPACEDIM; ++i) { os << "   " << face[i] << ": " << info.bc_names[i] << "\n"; }
    if (info.geom != nullptr) {
        os << " Domain geometry info\n";
        os << "   prob_lo:";
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { os << " " << info.geom->ProbLo(d); }
        os << "\n   prob_hi:";
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { os << " " << info.geom->ProbHi(d); }
        os << "\n   is_periodic:";
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { os << " " << info.geom->isPeriodic(d); }
        os << "\n# per-axis periodicity for yt (1 = periodic)\n";
        os << "Prob.lo_bc =";
        for (int d = 0; d < AMREX_SPACEDIM; ++d) { os << " " << (info.geom->isPeriodic(d) ? 1 : 0); }
        os << "\n";
    }

    section(os, "Model Information");
    auto marked = [&] (const std::string& key) { return std::string(userSet(key) ? "[*] " : "    ") + key; };
    os << marked("lbm.lattice_type") << " = " << info.lattice << "\n";
    os << marked("lbm.collision_model") << " = " << info.collision << "\n";
    for (const auto& [k, v] : info.model) { os << "    " << k << " = " << v << "\n"; }
    os << "# [*]: set in the inputs; collision.* are the rates in use, derived.* the lattice units\n";

    section(os, "Inputs File Parameters");
    if (g_captured) {
        os << g_user_table;
    } else {
        os << "# input parameters were not captured at start-up; the table below may include\n"
              "# entries added by AMReX itself\n";
        amrex::ParmParse::prettyPrintTable(os);
    }

    const auto unused = amrex::ParmParse::getUnusedInputs();
    if (!unused.empty()) {
        section(os, "Unused Inputs");
        for (const auto& u : unused) { os << "# " << u << "\n"; }
    }

    // yt chooses its dataset class by substring: keep other codes' names out of the file.
    std::string text = os.str();
    std::string lower(text.size(), ' ');
    std::transform(text.begin(), text.end(), lower.begin(), [] (unsigned char c) { return std::tolower(c); });
    for (const char* word : {"castro", "maestro", "nyx", "warpx"}) {
        if (lower.find(word) != std::string::npos) {
            amrex::Print() << "WARNING: job_info in " << dir << " contains \"" << word
                           << "\"; yt may misidentify the plotfile type\n";
        }
    }

    std::ofstream out(dir + "/job_info");
    if (!out) {
        amrex::Print() << "WARNING: could not write " << dir << "/job_info\n";
        return;
    }
    out << text;
}

std::map<std::string, std::string> readParams(const std::string& dir)
{
    std::map<std::string, std::string> params;
    std::ifstream in(dir + "/job_info");
    std::string line;
    auto trim = [] (std::string s) {
        const auto b = s.find_first_not_of(" \t");
        if (b == std::string::npos) { return std::string(); }
        const auto e = s.find_last_not_of(" \t\r");
        return s.substr(b, e - b + 1);
    };
    while (std::getline(in, line)) {
        line = line.substr(0, line.find('#'));
        const auto eq = line.find('=');
        if (eq == std::string::npos || line.find('=', eq + 1) != std::string::npos) { continue; }
        std::string key = trim(line.substr(0, eq));
        if (key.rfind("[*]", 0) == 0) { key = trim(key.substr(3)); }
        std::string value = trim(line.substr(eq + 1));
        // the inputs table quotes string values that were quoted (or added) as strings
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
            value = value.substr(1, value.size() - 2);
        }
        if (!key.empty()) { params[key] = value; }
    }
    return params;
}

} // namespace muphfasa::jobinfo
