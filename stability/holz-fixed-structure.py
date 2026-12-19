"""Adventitia of Holzapfel et al. (2015) with the histological structure held fixed.

The source took kappa_op = 0.493, kappa_ip = 0.116 and the fiber angle from histology of
a different but comparable tissue (their Sec. 2.1.1 and 4.1), held them fixed, and fitted
mu, k1, k2 alone.  This script repeats that fit on the canonical digitisation
(exp_data/holz15-new), without and with the non-auxetic constraint over 1 <= l1 <= 1.50,
within the bounds of bic-ladder.py (mu in [1, 60], k1 in [1, 600], k2 in [0.01, 100]).

For fixed gamma = k1/mu and k2 the transverse stretches do not depend on mu, so the axial
stress is mu times a function of (l1; gamma, k2) and the best mu is closed form.  The fit
is therefore a profile over the (gamma, k2) plane: a grid, then a bounded Nelder-Mead
refinement from the best grid point.

Checks: the published set reproduces the critical stretches of Table 4 (1.213 z, 1.290 th),
and I_4i > 1 along both published paths, so the tension-only switch of the source model
does not act there.
"""
import os
import io
import contextlib
import numpy as np
from scipy.optimize import minimize
import importlib.util as iu

_HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, _HERE)
import texvals as tv

# structure(), sigma1(), auxetic(), load() and hr from model-selection.py, without running
# its analyses (everything after the marker below).
_src = open(os.path.join(_HERE, "model-selection.py")).read()
_src = _src.split("# Only the recalibrated sets are scored.")[0]
_ns = {"__file__": os.path.join(_HERE, "model-selection.py")}
exec(compile(_src, "model-selection.py", "exec"), _ns)
structure, sigma1, auxetic, load, hr = (_ns[k] for k in ("structure", "sigma1", "auxetic", "load", "hr"))

_s = iu.spec_from_file_location("sv", os.path.join(_HERE, "survey.py"))
sv = iu.module_from_spec(_s)
with contextlib.redirect_stdout(io.StringIO()):
    _s.loader.exec_module(sv)

CASE, L1MAX = "Holzapfel adv.", 1.50
KOP, KIP, PHI = 0.493, 0.116, 42.01              # Table 4 of the source; PHI from the axial direction
A, B = 2 * KOP * KIP, 2 * KOP * (1 - 2 * KIP)
C = 1 - 3 * A - B
REP = (10.07, 5.89, 21.62)                       # mu [kPa], k1 [kPa], k2 of the source
MU_B, K1_B, K2_B = (1., 60.), (1., 600.), (0.01, 100.)


def onsets(mu, k1, k2):
    out = []
    for lo in (True, False):
        U, V, W = structure(A, B, C, PHI, lo)
        out.append(sv.crit(U, V, W, k1 / mu, k2, L1MAX))
    return out


# ---- checks on the published set -------------------------------------------------
cz, cth = onsets(*REP)
assert abs(cz - 1.213) < 1e-3 and abs(cth - 1.290) < 1e-3, (cz, cth)
g0, k0 = np.full(2, REP[1] / REP[0]), np.full(2, REP[2])
i4min = np.inf
for lo in (True, False):
    U, V, W = structure(A, B, C, PHI, lo)
    t = (0. if lo else np.pi / 2) - np.radians(PHI)
    for l1 in np.linspace(1.001, L1MAX, 300):
        l2, l3, E = hr.solve_l2(l1, U, V, W, g0, k0)
        i4min = min(i4min, l1 ** 2 * np.cos(t) ** 2 + l2 ** 2 * np.sin(t) ** 2)
assert i4min > 1., i4min
Uz, Vz, Wz = structure(A, B, C, PHI, True)
l3end = hr.solve_l2(L1MAX, Uz, Vz, Wz, g0, k0)[1]

# ---- fit with the structure fixed ------------------------------------------------
D = []
for lo in (True, False):
    le, se = load(CASE, lo)
    m = le <= L1MAX
    D.append((lo, le[m], se[m]))
Y = np.concatenate([d[2] for d in D])
SST = float(((Y - Y.mean()) ** 2).sum())


def best_mu(g, k2):
    """Closed-form mu for fixed (gamma, k2), clipped to the bounds; None if k1 leaves its bounds."""
    f = np.concatenate([sigma1(le, 1.0, g, k2, A, B, C, PHI, lo) for lo, le, se in D])
    if not np.all(np.isfinite(f)):
        return None
    mu = min(max(float(f @ Y / (f @ f)), MU_B[0]), MU_B[1])
    if not K1_B[0] <= mu * g <= K1_B[1]:
        return None
    return mu, float(((Y - mu * f) ** 2).sum())


def fit(constrained):
    best = None
    for g in np.logspace(np.log10(K1_B[0] / MU_B[1]), np.log10(K1_B[1] / MU_B[0]), 41):
        for k2 in np.logspace(np.log10(K2_B[0]), np.log10(K2_B[1]), 31):
            r = best_mu(g, k2)
            if r is None or (constrained and auxetic(r[0], r[0] * g, k2, A, B, C, PHI, L1MAX)):
                continue
            if best is None or r[1] < best[0]:
                best = (r[1], g, k2)

    def obj(x):
        g, k2 = np.exp(x)
        r = best_mu(g, k2)
        if r is None or (constrained and auxetic(r[0], r[0] * g, k2, A, B, C, PHI, L1MAX)):
            return 1e12
        return r[1]

    lb = [np.log(K1_B[0] / MU_B[1]), np.log(K2_B[0])]
    ub = [np.log(K1_B[1] / MU_B[0]), np.log(K2_B[1])]
    x = minimize(obj, np.log(best[1:]), method="Nelder-Mead", bounds=list(zip(lb, ub)),
                 options=dict(xatol=1e-5, fatol=1e-8, maxiter=600)).x
    g, k2 = np.exp(x)
    mu, sse = best_mu(g, k2)
    return dict(mu=mu, k1=mu * g, k2=k2, R2=1 - sse / SST,
                aux=auxetic(mu, mu * g, k2, A, B, C, PHI, L1MAX))


free = fit(False)
nonaux = fit(True)
fz, fth = onsets(free["mu"], free["k1"], free["k2"])
assert free["aux"] and not nonaux["aux"]
k2_at_bound = nonaux["k2"] < 1.01 * K2_B[0]
print(f"published: onsets {cz:.3f} (z) {cth:.3f} (th); min I4 {i4min:.4f}; l3({L1MAX}) z = {l3end:.4f}")
print(f"free     : R2 {free['R2']:.4f}  mu {free['mu']:.3f} k1 {free['k1']:.3f} k2 {free['k2']:.4f}"
      f"  auxetic from {fz:.3f} (z) {fth:.3f} (th)")
print(f"non-aux. : R2 {nonaux['R2']:.4f}  mu {nonaux['mu']:.3f} k1 {nonaux['k1']:.3f} k2 {nonaux['k2']:.4f}"
      f"  k2 at lower bound: {k2_at_bound}")

tv.emit("holz-fixed-structure", {
    "hf-free-Rtwo": tv.fmt(free["R2"], 4),
    "hf-free-lz": tv.fmt(fz, 2),
    "hf-free-lth": tv.fmt(fth, 2),
    "hf-nonaux-Rtwo": tv.fmt(nonaux["R2"], 2),
    "hf-nonaux-ktwo-at-bound": "yes" if k2_at_bound else "no",
    "hf-rep-lthree-end": tv.fmt(l3end, 2),
    "hf-rep-thick-pct": tv.fmt(100 * (l3end - 1), 0),
    "hf-rep-minIfour": tv.fmt(i4min, 3),
})
