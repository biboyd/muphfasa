// ISimulation.H — Non-templated interface implemented by SimulationImpl<LatticeTag>.
// Lets callers (main.cpp) drive the simulation without knowing which
// LatticeTag was selected at runtime; see SimulationFactory.H for how that
// selection happens.

#ifndef MUPHFASA_ISIMULATION_H
#define MUPHFASA_ISIMULATION_H

#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <LBM/CollisionParams.H>
#include <LBM/Units.H>

namespace muphfasa {

class ISimulation
{
public:
    virtual ~ISimulation() = default;

    // ── Lifecycle ─────────────────────────────────────────────────────────
    virtual void initialize() = 0;
    virtual void advance() = 0;
    virtual void updateMacroscopic(int step, bool phys) = 0;
    virtual void writeOutput(int step) = 0;

    // ── State accessors ───────────────────────────────────────────────────
    virtual const amrex::MultiFab& f()   const noexcept = 0;
    virtual const amrex::MultiFab& rho() const noexcept = 0;
    virtual const amrex::MultiFab& vel() const noexcept = 0;

    virtual amrex::Real time() const noexcept = 0;

    // First step index the main loop should run: 0 for a fresh start, or the
    // step after the checkpoint's when restarting (amr.restart).
    virtual int startStep() const noexcept = 0;

    // Lattice kinematic viscosity nu = cs2 (1/omega_shear - 1/2) of the
    // collision model in use (omega_shear: BGK omega, TRT omega+, MRT shear
    // rate; all 1/tau). Regression tests compare against analytic solutions with it.
    virtual amrex::Real viscosity() const noexcept = 0;

    // Resolved relaxation rates of the collision model (see CollisionParams.H).
    virtual const CollisionRates& collisionRates() const noexcept = 0;
    virtual const UnitConverter& units() const noexcept = 0;
    virtual const amrex::Geometry& geom() const noexcept = 0;
};

} // namespace muphfasa

#endif // MUPHFASA_ISIMULATION_H
