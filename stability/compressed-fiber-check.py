"""Does any surveyed coaxial set enter the compressed-fiber regime
within its reported tensile range, and would a tension-only switch change a verdict?

The reduction is confined to the tension branch P,Q>0 (Remark admis).  By that
remark, whenever the fibers are in extension (E >= 0) one has P>=1, Q>=1
automatically, so the branch can be left ONLY if the fiber invariant E goes
negative.  Under coaxial loading E collapses to a single scalar solved from
Phi(E)=0.  This script marches l1 over each set's reported range, in both loading
directions, and reports:

    min E    : the smallest fiber invariant reached on the path (E<0 => compressive)
    l1@min   : the axial stretch at which that minimum occurs
    E(l1max) : the fiber invariant at the end of the reported range
    E_floor  : the tension-branch boundary (P or Q -> 0); the reduction needs E>E_floor
    fail E<0 : grid points where the criterion fails (N2<0 or N3<0) while E<0

The reduction holds on every path where min E > E_floor.  A tension-only switch
(S_i = 0 for E_i < 0) gives the isotropic response wherever E<0 and leaves the
path unchanged wherever E>=0, so it changes a verdict only if some criterion
failure lies at a point with E<0.  If 'fail E<0' is zero on every path, the switch
changes no verdict of the survey.
"""
import os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
import importlib.util as iu

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_s = iu.spec_from_file_location("hr", os.path.join(_ROOT, "hyperbolic-reduction.py"))
hr = iu.module_from_spec(_s); _s.loader.exec_module(hr)

# reuse the survey definitions
_ss = iu.spec_from_file_location("sv", os.path.join(_HERE, "survey.py"))

# survey.py prints on import; silence it
import io, contextlib
sv = iu.module_from_spec(_ss)
with contextlib.redirect_stdout(io.StringIO()):
    _ss.loader.exec_module(sv)

NPATH = 2 * len(sv.SETS)

# The reduction needs P>0 and Q>0, i.e. E > E_floor.  E>=0 is a SUFFICIENT
# condition for that (Remark admis: E>=0 => P>=1, Q>=1) but not a necessary one:
# E can dip slightly below 0 and P,Q stay positive as long as E > E_floor.  The
# operative margin is therefore m = min_E - E_floor, which must stay > 0.
print(f"{'parameter set':30s} {'dir':4s} {'l1max':>6s} {'min E':>9s} {'l1@min':>7s} "
      f"{'E(l1max)':>9s} {'E_floor':>9s} {'margin':>8s} {'fail E<0':>9s}  branch")
print("-" * 112)

overall_minE = np.inf
worst_margin = np.inf
worst_name = ""
n_graze = n_end_comp = n_switch_fail = 0
rows = {}   # (set name, 'z'|'th') -> (min E, l1 at min, margin, E(l1max))
for name, src, model, mu, k1, k2, kw, phi, l1max in sv.SETS:
    A, B, C = sv.ABC(model, **kw)
    W = A + C
    for long_ in (True, False):
        t = (0. if long_ else np.pi/2) - np.radians(phi)
        U, V = A + B*np.cos(t)**2, A + B*np.sin(t)**2
        g, k = np.full(sv.NFAM, k1/mu), np.full(sv.NFAM, k2)
        grid = np.linspace(1.0 + 1e-6, l1max, 600)
        Es = np.array([hr.solve_l2(x, U, V, W, g, k)[2] for x in grid])
        i = Es.argmin()
        minE, l1min, Eend = Es[i], grid[i], Es[-1]
        # Sec. 2.4 of the manuscript: in tension E falls below zero only for U < 1/3
        assert (minE < -1e-9) == (U < 1 / 3), (name, long_, U, minE)
        overall_minE = min(overall_minE, minE)
        Efloor = hr.E_floor(V, W, g, k)
        margin = minE - Efloor
        if margin < worst_margin:
            worst_margin, worst_name = margin, f"{name} ({'z' if long_ else 'th'})"
        if minE < -1e-9:
            n_graze += 1
        if Eend < -1e-9:
            n_end_comp += 1
        # criterion failures located on compressive intervals
        nfail = 0
        for x, E in zip(grid, Es):
            if E < 0:
                N2, N3 = hr.N2_N3(x, U, V, W, g, k)[:2]
                nfail += min(N2, N3) < 0
        n_switch_fail += nfail > 0
        rows[(name, 'z' if long_ else 'th')] = (minE, l1min, margin, Eend)
        efl = f"{Efloor:.3f}" if np.isfinite(Efloor) else "-inf"
        branch = "ON (P,Q>0)" if margin > 0 else "LEFT"
        print(f"{name:30s} {'z' if long_ else 'th':4s} {l1max:6.2f} {minE:9.4f} "
              f"{l1min:7.3f} {Eend:9.4f} {efl:>9s} {margin:8.3f} {nfail:9d}  {branch}")

print("-" * 112)
print(f"\nSmallest fiber invariant over all sets/directions: min E   = {overall_minE:+.4f}")
print(f"Smallest tension-branch margin (min E - E_floor):        = {worst_margin:+.4f}"
      f"   [{worst_name}]")
print(f"Paths on which E falls below zero:                       = {n_graze} of {NPATH}")
print(f"Paths still compressive at l1max (E(l1max) < 0):         = {n_end_comp} of {NPATH}")
print(f"Paths with a criterion failure at a point with E < 0:    = {n_switch_fail} of {NPATH}")

# The Limitations text names the three deepest minima and the paths that end the
# range in compression.  Stop if the computed sets no longer match those names.
deepest = sorted(rows, key=lambda r: rows[r][0])[:3]
assert deepest == [("García A (newborn)", "z"), ("Esophagus IT, MN", "th"),
                   ("Esophagus Int, CN", "th")], deepest
end_comp = {r for r in rows if rows[r][3] < -1e-9}
assert end_comp == {("Esophagus Int, CN", "th"), ("Esophagus IT, MN", "th"),
                    ("Annulus fibrosus", "z")}, end_comp

# Values the manuscript reads (Limitations).  Each named path is looked up by the
# set name of survey.SETS, so a renamed set fails here instead of printing a stale value.
import texvals as tv
vals = {
    "cf-npaths": NPATH, "cf-npaths-word": tv.word(NPATH),
    "cf-nneg": n_graze, "cf-nneg-word": tv.word(n_graze),
    "cf-nend": n_end_comp, "cf-nend-word": tv.word(n_end_comp),
    "cf-nfailneg": n_switch_fail,
    "cf-minmargin": tv.fmt(worst_margin, 3),
    "cf-margin-iliac0226": tv.fmt(min(rows[("Iliac adv., $\\kappa=0.226$", d)][2]
                                      for d in ("z", "th")), 3),
}
for key, path in (("garciaAz", ("García A (newborn)", "z")),
                  ("esoITMNth", ("Esophagus IT, MN", "th")),
                  ("esoIntCNth", ("Esophagus Int, CN", "th"))):
    minE, l1min = rows[path][:2]
    vals[f"cf-minE-{key}"] = tv.fmt(minE, 3)
    vals[f"cf-l1-{key}"] = tv.fmt(l1min, 2)
tv.emit("compressed-fiber-check", vals)
