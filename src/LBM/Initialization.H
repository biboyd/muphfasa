// Initialization.H — Initial-condition strategies for the distributions.
//
// SimulationImpl::setInitialConditions() always seeds f = feq(rho, u) from the
// target (rho, u) of initData(). The strategy chosen with init.strategy
// (InputParser.H) then decides whether that is the end of it or whether the
// seed is relaxed further:
//
//   Equilibrium         nothing more (the historical behaviour, bit-identical).
//   FixedVelocityRelax  Mei-style iterative initialization (Mei, Luo, Lallemand
//                       & d'Humieres 2006): pseudo-timesteps with the velocity
//                       held at the target, so the density and the
//                       non-equilibrium part adjust to it and to the boundary
//                       conditions, followed by one velocity-reset pass.
//
// A new strategy is one enum value here, one case in
// SimulationImpl::setInitialConditions() and its kernels in Initialization.cpp.
//
// Kernels follow the fused pull/collide kernels of Collision.H: templated on
// lattice, collision model and body-force policy (NoForce / GuoForce), plus
// EB overloads that skip solid nodes. The whole relaxation (pseudo-step loop,
// convergence checks, reset pass) is relaxFixedVelocity() below; SimulationImpl
// only supplies its state, the target velocity and its ghost-cell fill (it owns
// the BC functors) as a callback.

#ifndef MUPHFASA_INITIALIZATION_H
#define MUPHFASA_INITIALIZATION_H

#include <AMReX_Array.H>
#include <AMReX_Config.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include "Collision.H"

#ifdef AMREX_USE_EB
#include <AMReX_EBFabFactory.H>
#endif

#include <functional>
#include <string>
#include <vector>

namespace muphfasa {

template <typename LatticeTag> class GeometryHandler;   // Geometry/GeometryHandler.H

// ── Strategy selection ────────────────────────────────────────────────────
enum class InitStrategy { Equilibrium, FixedVelocityRelax };

// "equilibrium" | "relax"; aborts with a message on any other name.
InitStrategy parseInitStrategy(const std::string& name);

// ── Loop-control decision (pure, so the abort policy is unit-testable) ────
//   Continue          keep iterating
//   Converged         residual < tol
//   MaxIterPass       max_iter reached without converging, run_on_max = true:
//                     warn and carry on
//   MaxIterAbort      max_iter reached without converging, run_on_max = false
enum class RelaxOutcome { Continue, Converged, MaxIterPass, MaxIterAbort };

// `residual` is the latest convergence measure, `iter` the number of
// pseudo-steps taken so far.
RelaxOutcome relaxOutcome(amrex::Real residual, amrex::Real tol,
                          int iter, int max_iter, bool run_on_max) noexcept;

// ── What sets the mean density ────────────────────────────────────────────
// The pseudo-steps hold the velocity, not the density, so what fixes the mean density
// depends on the boundary faces (the names of InputParser::bcNames):
//   Anchored        some face fixes the level or the mass flux: PressureOutlet imposes
//                   rho_out; Inflow / InflowParabolic inject the fixed mass flux
//                   rho_in U.n (moving-wall bounce-back, BounceBack.H; this pins the flux,
//                   not the level). The mean must settle at the value these impose, so its
//                   change counts towards convergence. If it never settles the target is
//                   incompatible with the open faces (e.g. an Inflow into a quiescent
//                   target with no outlet: mass accumulates) and max_iter is the outcome.
//   Conserved       only Periodic / NoSlip / FreeSlip / MovingWall faces: mass is conserved, the mean
//                   is set by the initial mass and should not move. Bouzidi EB walls are not
//                   mass-conservative, so with EB it creeps without end; that creep is not
//                   counted (the relaxation would never finish) but reported.
//   OpenUnanchored  a zero-gradient Outflow and no Anchored face: nothing fixes the level
//                   or the flux. The mean is a nearly free mode and is not counted, but a
//                   mean that still drifts at convergence (mass leaving or entering through
//                   the outflow, i.e. the target's net boundary flux is not zero) is reported.
// The first matching row wins (Anchored before OpenUnanchored before Conserved).
enum class MeanDensityMode { Anchored, Conserved, OpenUnanchored };
MeanDensityMode meanDensityMode(const std::vector<std::string>& bc_names) noexcept;

// Warning about a mean density that is still changing when the relaxation stops, or ""
// if it is not: |window_change| (the mean change over the last check window of
// `window` pseudo-steps) >= max(tol, 1000 machine epsilon). The text names the likely cause for `mode`; has_eb
// selects the Bouzidi explanation for the Conserved mode. Pure, so it is unit-testable.
std::string relaxMeanDriftWarning(MeanDensityMode mode, bool has_eb,
                                  amrex::Real window_change, int window, amrex::Real tol);

// ── Fixed-velocity pull / collide pseudo-step ─────────────────────────────
// One pseudo-step of the relaxation: exactly pullCollideFusedMF, except that
// the velocity used for feq (and for the Guo term) is the prescribed
// u_target (AMREX_SPACEDIM comps, lattice units) instead of the moment of the
// streamed populations. fout gets the post-collision populations.
//   rho_out (1 comp)           density of the streamed populations
//   u_out   (AMREX_SPACEDIM)   hydrodynamic velocity of the streamed populations
//                              (force-aware); a diagnostic, it is NOT what feq used
// Both scratch MultiFabs are written on valid fluid cells only (every valid
// cell without EB); set them to zero beforehand so solid nodes read zero.
// u_target needs no ghost cells. fin needs filled ghost cells, like advance().
//
// Forcing. The collide is the production (Guo) collide evaluated at the physical velocity
// u_target, in feq and in the force term alike, so a forced steady state of the real
// problem whose velocity is u_target is also a fixed point of the pseudo-steps, and there
// the streamed velocity equals u_target (forced EB pipe regression: ~1e-15 in the core).
// Per cell the raw momentum j = sum c f goes
//     j+ = (1 - omega) j + omega rho u_target + (1 - omega/2) F,
// so the force moves the fixed point but not the stability factor (1 - omega).
// (omega is the rate the momentum relaxes at: BGK omega, TRT omega-, MRT the
// momentum rows' rate, also omega-; see CollideCell in Collision.H.) Where
// u_target does not balance the momentum equation the streamed velocity settles at an
// offset instead; in a uniform periodic box (which has no steady state) it is exactly
// u_target + F/(omega rho). The velocity-reset pass removes that offset. Holding the
// collide at u_target - F/(omega rho) (i.e. a target momentum rho u_target - F/2) would
// cancel it for the uniform box but shift every balanced target by -F/(omega rho).
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFixedVelocityMF(const amrex::MultiFab& fin_mf,
                                amrex::MultiFab&       fout_mf,
                                const amrex::MultiFab& u_target_mf,
                                amrex::MultiFab&       rho_out_mf,
                                amrex::MultiFab&       u_out_mf,
                                CollisionParams<LatticeTag, CollisionModel> const&            p,
                                Force const&           force);

// ── Velocity reset (preserves mass and the non-equilibrium part) ──────────
// Done in two steps so that the correction lands in the frame the velocity is
// reported in (updateMacroscopic and the next collide both stream first).
//
// 1. computeVelocityResetDelta: for the STREAMED populations f_p (valid cells of
//    f_pulled_mf), per cell x whose populations all come from fluid cells (every
//    source x - c_n, x itself included, is inside geom's domain or across a periodic
//    face; with the EB overload also a fluid node, ebIsSolidNode of EBClassify.H)
//        delta_n(x) = feq_n(rho, u_target) - feq_n(rho, u_cur)
//    with rho = sum f_p, u_cur = hydrodynamic velocity of f_p (force-aware).
//    The equilibrium reproduces mass and momentum exactly, so sum_n delta_n = 0
//    and the hydrodynamic velocity of f_p + delta is exactly u_target. Other cells
//    (wall, embedded boundary, domain edge, solid) get delta = 0.
//    u_target_mf needs no ghosts. delta_mf (Q comps, >= 1 ghost cell) must be zero
//    beforehand.
// 2. applyVelocityResetDelta: push the correction back to where it was streamed
//    from, f_post(y, n) += delta(y + c_n, n) on valid cells y. delta's ghost cells
//    must hold the neighbouring / periodic-image values (FillBoundary), ghosts outside
//    the domain stay zero. Every delta_n(x) reaches exactly one fluid population, so
//    the total mass is unchanged, and streaming f_post gives f_p + delta at every
//    corrected cell.
template <typename LatticeTag, typename Force>
void computeVelocityResetDelta(const amrex::MultiFab& f_pulled_mf,
                               const amrex::MultiFab& u_target_mf,
                               const amrex::Geometry& geom,
                               amrex::MultiFab&       delta_mf,
                               Force const&           force);

template <typename LatticeTag>
void applyVelocityResetDelta(amrex::MultiFab&       f_post_mf,
                             const amrex::MultiFab& delta_mf);

#ifdef AMREX_USE_EB

// EB variant overload of the relaxPopulationChange. Takes in an EB factory
// to skip solid regions otherwise same as non-EB variant
template <typename LatticeTag>
amrex::Real relaxPopulationChange(const amrex::MultiFab& f_new, const amrex::MultiFab& f_old,
                                  const amrex::EBFArrayBoxFactory& factory);

// EB variant of the fixed-velocity pseudo-step: covered cells and cut cells with
// vfrac <= 1/2 (solid nodes, ebIsSolidNode) are skipped, as in the EB pullCollideFusedMF.
template <typename LatticeTag, typename CollisionModel, typename Force>
void pullCollideFixedVelocityMF(const amrex::MultiFab& fin_mf,
                                amrex::MultiFab&       fout_mf,
                                const amrex::EBFArrayBoxFactory& factory,
                                const amrex::MultiFab& u_target_mf,
                                amrex::MultiFab&       rho_out_mf,
                                amrex::MultiFab&       u_out_mf,
                                CollisionParams<LatticeTag, CollisionModel> const&            p,
                                Force const&           force);

// EB variant of computeVelocityResetDelta: also leaves delta = 0 at cells with a solid
// source (covered, or cut with vfrac <= 1/2), classified from the factory's cell flags
// and volume fractions, ghost layer included (the factory has LatticeTag::nGhost ghosts).
template <typename LatticeTag, typename Force>
void computeVelocityResetDelta(const amrex::MultiFab&           f_pulled_mf,
                               const amrex::MultiFab&           u_target_mf,
                               const amrex::Geometry&           geom,
                               const amrex::EBFArrayBoxFactory& factory,
                               amrex::MultiFab&                 delta_mf,
                               Force const&                     force);
#endif // AMREX_USE_EB

// ── Fixed-velocity relaxation driver ──────────────────────────────────────
// Settings of the relaxation (the init.* keys, see InputParser.H) plus what sets the mean
// density (meanDensityMode of the boundary faces).
struct RelaxControl {
    int             max_iter       = 10000;
    amrex::Real     tol            = amrex::Real(1.0e-10);
    int             check_interval = 10;
    bool            final_reset    = true;
    bool            run_on_max     = false;
    MeanDensityMode density_mode   = MeanDensityMode::Conserved;
};

struct RelaxResult {
    RelaxOutcome outcome     = RelaxOutcome::Continue;   // Converged or MaxIterPass on return
    int          iterations  = 0;                        // pseudo-steps taken
    amrex::Real  residual    = 0;                        // last convergence measure
    amrex::Real  mean_rho_seed    = 0;                   // mean fluid density, seed / relaxed
    amrex::Real  mean_rho_relaxed = 0;
    amrex::Real  mean_drift  = 0;       // mean density change per pseudo-step, last check window
    bool         mean_drifting = false; // that change over the window was >= tol (warned)
    amrex::Real  velocity_offset = 0;   // max|u_streamed - u_target| at the end of the loop,
                                        // i.e. what the reset pass corrects (where it applies)
};

// Relax the populations in `fin` with the velocity held at `u_target` (lattice units,
// AMREX_SPACEDIM comps, no ghosts needed):
//   1. reference moments of the seed (what the pseudo-step kernel reports for it);
//   2. pseudo-steps: pullCollideFixedVelocityMF -> swap(fin, fout) -> fill_ghosts(),
//      i.e. advance() with the held velocity, BCs and EB active, no physical time;
//   3. every ctl.check_interval steps the residual
//          max( max|d rho - mean d rho|, max|d u|, d f [, |mean d rho| if Anchored] )
//      over the fluid cells, d rho and d u against the previous check (relaxDensityChange,
//      relaxMaxChange), d f over the last pseudo-step (relaxPopulationChange), decided by
//      relaxOutcome. MaxIterAbort calls amrex::Abort. A mean density still drifting at the
//      last check is reported (relaxMeanDriftWarning);
//   4. if ctl.final_reset, the velocity-reset pass (computeVelocityResetDelta, EB overload
//      when geom_handler has an embedded boundary / applyVelocityResetDelta).
// Implemented as small helpers in Initialization.cpp (pseudo-step, check, report, reset).
// On entry `fin` holds the seed (post-collision frame, as m_fin); its ghost cells need
// not be filled. On return `fin` holds the relaxed state with ghost cells filled; `fout`
// is scratch. The two MultiFabs are swapped by value (std::swap), so the caller's `fin`
// object is the current state throughout: fill_ghosts() must fill the ghost cells of
// that object (FillBoundary, physical BCs, EB), e.g. SimulationImpl::fillGhostCells().
// fin / fout / u_target must live on the BoxArray and DistributionMapping of geom_handler.
template <typename LatticeTag, typename CollisionModel, typename Force>
RelaxResult relaxFixedVelocity(amrex::MultiFab&                   fin,
                               amrex::MultiFab&                   fout,
                               const amrex::MultiFab&             u_target,
                               const GeometryHandler<LatticeTag>& geom_handler,
                               CollisionParams<LatticeTag, CollisionModel> const&                        p,
                               Force const&                       force,
                               const RelaxControl&                ctl,
                               const std::function<void()>&       fill_ghosts);

// ── Convergence measures (valid cells, global over ranks) ─────────────────
// max |a - b| over all components of two MultiFabs on the same layout. The
// relaxation applies it to the streamed velocity between checks (and, next to the
// density change below, to rho): the density alone can be converged while the
// momentum is still relaxing (e.g. uniform forced flow), so the stopping residual
// combines them.
amrex::Real relaxMaxChange(const amrex::MultiFab& a, const amrex::MultiFab& b);

// Change of a density field between two checks over the fluid cells (rho_cur > 0;
// solid nodes carry rho = 0), split into its mean and the rest:
//   mean  = mean(rho_cur - rho_prev)
//   fluct = max |(rho_cur - rho_prev) - mean|
// A non-conservative boundary treatment (e.g. Bouzidi walls) lets the mean density
// creep forever while the field shape has long settled; the loop therefore only
// counts `mean` towards convergence in the Anchored mode (MeanDensityMode).
struct RelaxDensityChange { amrex::Real mean = 0; amrex::Real fluct = 0; };
RelaxDensityChange relaxDensityChange(const amrex::MultiFab& rho_cur, const amrex::MultiFab& rho_prev);

// Change of the populations over one pseudo-step, with the change of the local density
// scaled out:
//     max over fluid cells (rho > 0) and n of | f_new_n rho_old / rho_new - f_old_n |,
// It sees the kinetic (non-hydrodynamic) modes that density and velocity do not, e.g. a
// slowly decaying or period-2 ghost mode for omega near 2, which a comparison of
// checks an even number of steps apart would miss. The density change itself is
// measured by relaxDensityChange; scaling it out keeps a uniform mean creep (Bouzidi
// walls) from blocking convergence here too. f_new / f_old: LatticeTag::Q comps, same layout;
template <typename LatticeTag>
amrex::Real relaxPopulationChange(const amrex::MultiFab& f_new, const amrex::MultiFab& f_old);

// Mean density over the fluid cells (rho > 0).
amrex::Real relaxMeanDensity(const amrex::MultiFab& rho);

} // namespace muphfasa

#endif // MUPHFASA_INITIALIZATION_H
