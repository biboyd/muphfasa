// test_jobinfo.cpp — job_info writer and reader (src/IO/JobInfo.{H,cpp}).
// Writes a job_info for a made-up run and parses it back:
//   - all sections present, version and AMReX version recorded
//   - "Prob.lo_bc" has one entry per dimension, 1 on periodic axes (yt reads it)
//   - lattice, collision model and collision.* / derived.* entries round-trip
//     through readParams(), with "[*]" markers stripped
//   - user-set keys are marked [*] once captureUserInputs() has run; before
//     that the inputs table is written with a note
//   - no other code's name appears (yt picks its dataset class by substring)
//   - readParams() of a directory without job_info is empty

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_FileSystem.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>

#include "IO/JobInfo.H"
#include "LBM/CollisionParams.H"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

using namespace muphfasa;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what)
{
    if (!ok) {
        amrex::Print() << "    FAIL: " << what << "\n";
        ++g_failures;
    }
}

std::string slurp(const std::string& file)
{
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

jobinfo::RunInfo makeRunInfo(const amrex::Geometry& geom, const amrex::BoxArray& ba)
{
    RateReport rep;
    CollisionInputs in;
    in.model = "TRT";
    in.magic_param = 0.1875;
    const CollisionRates rates = resolveCollisionRates(in, 0.8, AMREX_SPACEDIM == 2 ? "D2Q9" : "D3Q19", rep);

    jobinfo::RunInfo info;
    info.kind = "Plotfile";
    info.step = 42;
    info.time_phys = 1.5;
    info.io_time = 0.01;
    info.lattice = AMREX_SPACEDIM == 2 ? "D2Q9" : "D3Q19";
    info.collision = "TRT";
    info.model = collisionKeyValues(rates);
    info.model.emplace_back("derived.nu_lat", "0.1");
    for (int i = 0; i < 2 * AMREX_SPACEDIM; ++i) { info.bc_names[i] = (i < 2) ? "Periodic" : "NoSlip"; }
    info.geom = &geom;
    info.ba = &ba;
    return info;
}

} // namespace

int main(int argc, char* argv[])
{
    jobinfo::recordCommandLine(argc, argv);
    amrex::Initialize(argc, argv);
    {
        amrex::Print() << "\n=== job_info writer (DIM=" << AMREX_SPACEDIM << ") ===\n";

        // x periodic, the other directions walls
        const amrex::Box domain(amrex::IntVect(0), amrex::IntVect(15));
        const amrex::RealBox rb({AMREX_D_DECL(0., 0., 0.)}, {AMREX_D_DECL(1., 1., 1.)});
        const amrex::Array<int, AMREX_SPACEDIM> periodic{AMREX_D_DECL(1, 0, 0)};
        const amrex::Geometry geom(domain, rb, 0, periodic);
        amrex::BoxArray ba(domain);
        ba.maxSize(8);

        const std::string dir1 = "test_jobinfo_dir1";
        const std::string dir2 = "test_jobinfo_dir2";
        const std::string dir3 = "test_jobinfo_none";
        amrex::UtilCreateCleanDirectory(dir1, false);
        amrex::UtilCreateCleanDirectory(dir2, false);
        amrex::UtilCreateCleanDirectory(dir3, false);

        {
            amrex::ParmParse pp("lbm");
            pp.add("collision_model", std::string("TRT"));
        }

        // 1) inputs not captured: the table is written with a note
        jobinfo::write(dir1, makeRunInfo(geom, ba));
        // 2) captured: user keys are marked [*]
        jobinfo::captureUserInputs();
        jobinfo::write(dir2, makeRunInfo(geom, ba));
        amrex::ParallelDescriptor::Barrier();

        const std::string text1 = slurp(dir1 + "/job_info");
        const std::string text2 = slurp(dir2 + "/job_info");
        for (const char* section : {" muphfasa Job Information", " Plotfile Information", " Build Information",
                                    " Grid Information", " Model Information", " Inputs File Parameters"}) {
            check(text2.find(section) != std::string::npos, std::string("missing section:") + section);
        }
        check(text2.find("muphfasa version: ") != std::string::npos, "muphfasa version not recorded");
        check(text2.find("AMReX version: ") != std::string::npos, "AMReX version not recorded");
        check(text1.find("were not captured") != std::string::npos, "missing note for uncaptured inputs");
        check(text2.find("were not captured") == std::string::npos, "note written although inputs were captured");
        check(text2.find("[*] lbm.collision_model = TRT") != std::string::npos, "user-set key not marked [*]");
        check(text1.find("[*] lbm.collision_model") == std::string::npos, "key marked [*] before capture");

        std::string lower(text2.size(), ' ');
        std::transform(text2.begin(), text2.end(), lower.begin(), [] (unsigned char c) { return std::tolower(c); });
        for (const char* word : {"castro", "maestro", "nyx", "warpx"}) {
            check(lower.find(word) == std::string::npos, std::string("job_info contains ") + word);
        }

        const auto params = jobinfo::readParams(dir2);
        const std::string lo_bc = AMREX_SPACEDIM == 2 ? "1 0" : "1 0 0";
        check(params.count("Prob.lo_bc") && params.at("Prob.lo_bc") == lo_bc, "Prob.lo_bc wrong or missing");
        check(params.count("lbm.collision_model") && params.at("lbm.collision_model") == "TRT",
              "lbm.collision_model not readable");
        check(params.count("collision.magic_param") && std::stod(params.at("collision.magic_param")) == 0.1875,
              "collision.magic_param not readable");
        check(params.count("collision.omega_minus") > 0, "collision.omega_minus missing");
        check(params.count("derived.nu_lat") > 0, "derived.nu_lat missing");
        check(jobinfo::readParams(dir3).empty(), "readParams of a directory without job_info is not empty");

        if (amrex::ParallelDescriptor::IOProcessor()) {
            for (const auto& d : {dir1, dir2, dir3}) { amrex::FileSystem::RemoveAll(d); }
        }

        if (g_failures == 0) {
            amrex::Print() << "All job_info tests passed.\n";
        } else {
            amrex::Print() << g_failures << " job_info check(s) FAILED.\n";
        }
    }
    amrex::Finalize();
    return g_failures == 0 ? 0 : 1;
}
