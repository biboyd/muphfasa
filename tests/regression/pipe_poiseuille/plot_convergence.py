#!/usr/bin/env python3
"""
plot_convergence.py — convergence and velocity-profile plots for the
EB pipe_poiseuille (3D) regression test.

Takes a convergence directory (e.g. ``halfway/`` or ``bouzidi/``) that
contains one sub-directory per resolution ``3d_N<N>/`` with a ``run.log``
and at least one ``plt*`` plotfile.  Produces in that directory:

* ``convergence.png`` — log-log error vs resolution (l2, max)
* ``vel_profile.png``   — normalized velocity profile vs analytic parabola

Usage:
  source ~/.venv/bin/activate
  python plot_convergence.py halfway
  python plot_convergence.py bouzidi
  python plot_convergence.py halfway bouzidi   # multiple dirs
  python plot_convergence.py --all            # both if present

The script uses only the Python standard library + matplotlib + numpy + yt
(all in ~/.venv).  Plotfiles are AMReX BoxLib format read via yt.
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# yt is only needed for the velocity profile
try:
    import yt
    yt.set_log_level(40)  # suppress INFO
    HAS_YT = True
except ImportError:
    HAS_YT = False

HERE = Path(__file__).resolve().parent

# physical constants for the pipe (see inputs3d and convergence.py)
R_PHYS = 0.4
CY_PHYS = 0.515
CZ_PHYS = 0.485
L_PHYS = 0.8          # ref_length (diameter)
U_REF = 1.25
RE = 20.0
NU_PHYS = U_REF * L_PHYS / RE  # 0.05
# analytic lattice U_max is constant (diffusive scaling keeps it 0.05)
# physical predicted Umax = F*R^2/(4*nu) with F=0.03125*N
# =0.025*N  (see inputs3d: F_lat=3.125e-4, Umax_lat=0.05)
def predicted_umax_phys(N):
    return 0.025 * N

RESULT_RE = re.compile(
    r"RESULT max_rel_err=(\S+) l2_rel_err=(\S+) max_transverse=(\S+) "
    r"flow_rel_err=(\S+) steady_drift=(\S+)"
)

def parse_runlog(runlog: Path):
    text = runlog.read_text()
    m = RESULT_RE.search(text)
    if not m:
        raise RuntimeError(f"no RESULT line in {runlog}")
    return {
        "max_rel_err": float(m.group(1)),
        "l2_rel_err": float(m.group(2)),
        "max_transverse": float(m.group(3)),
        "flow_rel_err": float(m.group(4)),
        "steady_drift": float(m.group(5)),
    }

def find_cases(conv_dir: Path):
    """Return sorted list of (N, case_dir) for 3d_N* subdirs."""
    cases = []
    for p in conv_dir.iterdir():
        if p.is_dir() and p.name.startswith("3d_N"):
            try:
                N = int(p.name.split("_N")[1])
            except ValueError:
                continue
            if (p / "run.log").exists():
                cases.append((N, p))
    cases.sort()
    return cases

def find_last_plotfile(case_dir: Path):
    """Return the last plt* directory (highest number)."""
    plts = sorted(case_dir.glob("plt*"))
    if not plts:
        return None
    # sort by numeric suffix
    def key(p):
        try:
            return int(p.name.replace("plt",""))
        except:
            return -1
    plts.sort(key=key)
    return plts[-1]

def plot_convergence(conv_dir: Path, cases):
    rows = []
    for N, cdir in cases:
        stats = parse_runlog(cdir / "run.log")
        rows.append({"N": N, "dx": 1.0/N, **stats})
    rows.sort(key=lambda r: r["N"])

    # compute observed orders
    for i in range(1, len(rows)):
        prev, cur = rows[i-1], rows[i]
        ratio = cur["N"]/prev["N"]
        for k in ("l2_rel_err", "max_rel_err"):
            if prev[k] > 0 and cur[k] > 0:
                cur[f"order_{k}"] = np.log(prev[k]/cur[k]) / np.log(ratio)

    # plot
    fig, ax = plt.subplots(figsize=(6,5))
    Ns = np.array([r["N"] for r in rows])
    for key, label, marker, color in [
        ("l2_rel_err", "L2", "o", "C0"),
        ("max_rel_err", "max", "s", "C1"),
    ]:
        vals = np.array([r[key] for r in rows])
        ax.loglog(Ns, vals, marker+"-", color=color, label=label)
        # annotate order
        for i, r in enumerate(rows):
            if i==0: continue
            ord_key = f"order_{key}"
            if ord_key in r:
                ax.text(Ns[i], vals[i], f"{r[ord_key]:.2f}", fontsize=7, ha="left", va="bottom", color=color)

    # reference slopes
    if len(rows) >= 2:
        # anchor at first point
        for slope, style, lab in [(1, "k--", "1st order"), (2, "k:", "2nd order")]:
            ref = rows[0]["l2_rel_err"] * (Ns/ Ns[0])**(-slope)
            ax.loglog(Ns, ref, style, alpha=0.5, label=lab)

    ax.set_xlabel("N (cells per Ly, dx=1/N)")
    ax.set_ylabel("relative error")
    ax.set_title(f"Convergence — {conv_dir.name} (pipe Poiseuille 3D)")
    ax.grid(True, which="both", ls=":", alpha=0.7)
    ax.legend(fontsize=8)
    # invert? No, N increasing to right is natural
    out = conv_dir / "convergence.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")
    # print table
    print(f"{'N':>5} {'l2':>12} {'order':>7} {'max':>12} {'order':>7}")
    for r in rows:
        o_l2 = f"{r.get('order_l2_rel_err', float('nan')):.2f}" if "order_l2_rel_err" in r else "  -"
        o_max = f"{r.get('order_max_rel_err', float('nan')):.2f}" if "order_max_rel_err" in r else "  -"
        print(f"{r['N']:5d} {r['l2_rel_err']:12.4e} {o_l2:>7} {r['max_rel_err']:12.4e} {o_max:>7}")
    return rows

def extract_profile(plotfile: Path, eb_center_y=CY_PHYS, eb_center_z=CZ_PHYS, eb_radius=R_PHYS):
    """Return (y_norm, vx_norm) for a y-line through the pipe centre.
    Normalized: y_norm = (y - cy)/R, vx_norm = vx / Umax_pred_phys(N)
    where vx is physical velocity averaged over x.
    """
    if not HAS_YT:
        raise RuntimeError("yt not available")
    ds = yt.load(str(plotfile))
    # domain and resolution
    Nx, Ny, Nz = [int(v) for v in ds.domain_dimensions]
    # dx physical
    dx = float(ds.domain_width[1] / Ny)  # y width =1
    # infer N from Ny (since Ny = N, Ly=1 => N=1/dx)
    N = int(round(1.0/dx))
    # covering grid
    cg = ds.covering_grid(level=0, left_edge=ds.domain_left_edge, dims=ds.domain_dimensions)
    vx = cg["boxlib","vx"].v  # shape (Nx,Ny,Nz) == (x,y,z)
    # average over x (periodic)
    vx_mean = vx.mean(axis=0)  # (Ny,Nz)
    # physical coordinates
    y_coords = np.array([(j+0.5)*dx for j in range(Ny)])
    z_coords = np.array([(k+0.5)*dx for k in range(Nz)])
    # find z index closest to pipe centre
    jz = int(np.argmin(np.abs(z_coords - eb_center_z)))
    # y profile at that z
    vx_line = vx_mean[:, jz]  # Ny
    # predicted physical Umax for this N
    umax_pred = predicted_umax_phys(N)
    # normalize velocity by predicted max (0-1)
    vx_norm = vx_line / umax_pred
    # normalized radius coordinate
    y_norm = (y_coords - eb_center_y) / eb_radius
    # mask to inside pipe where analytic is defined (|y_norm| <=1) but we keep all for visualization;
    # solid outside will be 0
    return y_norm, vx_norm, N, dx, umax_pred

def plot_velocity(conv_dir: Path, cases):
    if not HAS_YT:
        print("yt not available, skipping vel_profile")
        return
    fig, ax = plt.subplots(figsize=(6,5))
    # analytic reference
    r = np.linspace(-1, 1, 400)
    analytic = 1 - r**2
    analytic = np.clip(analytic, 0, 1)
    ax.plot(r, analytic, "k-", lw=2, label="analytic $1-(r/R)^2$")

    for N, cdir in cases:
        pltfile = find_last_plotfile(cdir)
        if pltfile is None:
            print(f"no plotfile in {cdir}, skipping")
            continue
        y_norm, vx_norm, Nfound, dx, umax_pred = extract_profile(pltfile)
        # sort by y_norm for line plot
        order = np.argsort(y_norm)
        ax.plot(y_norm[order], vx_norm[order], "o-", ms=4, label=f"N={N} (dx={dx:.4f})", alpha=0.8)

    ax.set_xlabel(r"$(y - c_y)/R$  (normalized radius)")
    ax.set_ylabel(r"$u_x / U_{\max}$  (normalized velocity)")
    ax.set_title(f"Velocity profile — {conv_dir.name} (pipe Poiseuille)")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(fontsize=8, loc="upper right")
    out = conv_dir / "vel_profile.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")

def process_one(conv_dir: Path):
    conv_dir = conv_dir.resolve()
    if not conv_dir.is_dir():
        print(f"not a directory: {conv_dir}", file=sys.stderr)
        return 1
    cases = find_cases(conv_dir)
    if not cases:
        print(f"no 3d_N* cases in {conv_dir}", file=sys.stderr)
        return 1
    print(f"Found {len(cases)} cases in {conv_dir}: {[n for n,_ in cases]}")
    plot_convergence(conv_dir, cases)
    plot_velocity(conv_dir, cases)
    return 0

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("convergence_dir", nargs="*", type=Path, help="convergence directory (e.g. halfway/ bouzidi/)")
    parser.add_argument("--all", action="store_true", help="process both halfway/ and bouzidi/ if present")
    args = parser.parse_args()

    dirs = list(args.convergence_dir)
    if args.all or not dirs:
        for name in ["halfway", "bouzidi"]:
            p = HERE / name
            if p.is_dir():
                dirs.append(p)
        if not dirs:
            # fallback: use HERE itself if it contains cases
            if find_cases(HERE):
                dirs = [HERE]

    if not dirs:
        parser.error("no convergence_dir given and none found")

    ret = 0
    for d in dirs:
        ret |= process_one(d)
    return ret

if __name__ == "__main__":
    sys.exit(main())
