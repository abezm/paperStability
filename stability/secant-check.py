"""Secant check of the survey and of the recalibrated sets.

The arterial measurements that motivate the criterion report SECANT ratios,
nu_k^s = -ln(l_k)/ln(l1), whereas the criterion constrains the INCREMENTAL Poisson
functions nu_k.  A positive secant ratio means only l_k < 1.  This script reports,
for every published set and loading direction:
  l1cr   first stretch at which the incremental criterion fails (survey.crit);
  l1sec  first stretch at which a transverse stretch exceeds 1, i.e. the secant
         ratio turns negative (None if it never does inside the range);
and, for the four recalibrated sets, the secant ratio nu_3^s over the strain range,
to compare with the measured out-of-plane range 0.5-0.7 (Skacel and Bursa, 2022).
"""
import os
import io
import contextlib
import numpy as np
import importlib.util as iu

_HERE = os.path.dirname(os.path.abspath(__file__))
_sv = iu.spec_from_file_location("sv", os.path.join(_HERE, "survey.py"))
sv = iu.module_from_spec(_sv)
with contextlib.redirect_stdout(io.StringIO()):
    _sv.loader.exec_module(sv)
hr = sv.hr
NFAM = sv.NFAM


def path(U, V, W, gam, k2, l1max, npts=900):
    g = np.full(NFAM, gam); k = np.full(NFAM, k2)
    xs = np.linspace(1.002, l1max, npts)
    l2 = np.empty_like(xs); l3 = np.empty_like(xs)
    for j, x in enumerate(xs):
        l2[j], l3[j], _ = hr.solve_l2(x, U, V, W, g, k)
    return xs, l2, l3


def first_above_one(xs, l):
    idx = np.where(l > 1.)[0]
    if idx.size == 0:
        return None
    i = idx[0]
    if i == 0:
        return xs[0]
    f = (1. - l[i - 1]) / (l[i] - l[i - 1])
    return xs[i - 1] + f * (xs[i] - xs[i - 1])


def UV(A, B, phi, longitudinal):
    t = (0. if longitudinal else np.pi / 2) - np.radians(phi)
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2


f3 = lambda c: f"{c:.3f}" if c is not None else "  --  "
print(f"{'parameter set':34s} {'dir':3s} {'W':>6s} {'l1cr':>7s} {'l1sec':>7s} {'which':>5s} {'l1max':>6s}")
print("-" * 76)
rows = []
L3MAX = {}          # largest lambda_3 of the iliac adventitia, kappa = 0.226, per direction
for name, src, model, mu, k1, k2, kw, phi, l1max in sv.SETS:
    A, B, C = sv.ABC(model, **kw); W = A + C
    for d, longi in (("z", True), ("th", False)):
        U, V = UV(A, B, phi, longi)
        cr = sv.crit(U, V, W, k1 / mu, k2, l1max)
        xs, l2, l3 = path(U, V, W, k1 / mu, k2, l1max)
        if name == "Iliac adv., $\\kappa=0.226$":
            L3MAX[d] = l3.max()
        s2, s3 = first_above_one(xs, l2), first_above_one(xs, l3)
        cand = [(s, w) for s, w in ((s2, "l2"), (s3, "l3")) if s is not None]
        sec, which = min(cand) if cand else (None, "")
        rows.append((name, d, W, cr, sec, which, l1max))
        if cr is not None or sec is not None:
            print(f"{name:34s} {d:3s} {W:6.3f} {f3(cr):>7s} {f3(sec):>7s} {which:>5s} {l1max:6.2f}")

# Guard for the survey text: every set with W = 0 is auxetic inside its reported range
# (Corollary large(ii) is then never needed beyond the tested range).
wzero = sorted({r[0] for r in rows if abs(r[2]) < 1e-12})
wzero_out = [n for n in wzero if all(r[3] is None for r in rows if r[0] == n)]
assert not wzero_out, f"W = 0 sets non-auxetic over their range: {wzero_out}"
print(f"\nAll {len(wzero)} sets with W = 0 are auxetic inside their reported range")

print("\nAuxetic set-direction pairs (incremental) and their secant status:")
aux_pairs = [r for r in rows if r[3] is not None and r[0] != "Annulus fibrosus"]
sec_in = [r for r in aux_pairs if r[4] is not None]
print(f"  {len(aux_pairs)} incremental failures (annulus aside), "
      f"{len(sec_in)} of them with a transverse stretch above 1 inside the range")
aux_sets = sorted({r[0] for r in aux_pairs})
sec_sets = sorted({r[0] for r in sec_in})
print(f"  sets: {len(aux_sets)} incremental-auxetic, {len(sec_sets)} also secant-auxetic in range")
print("  incremental only:", [s for s in aux_sets if s not in sec_sets])
lag = [r[4] - r[3] for r in sec_in]
if lag:
    print(f"  lag l1sec - l1cr: min {min(lag):.3f}, max {max(lag):.3f}")

# Recalibrated sets: constrained-optimum.py, at full precision.
def AB_hno(kop, kip):
    A = 2 * kop * kip; B = 2 * kop * (1 - 2 * kip)
    return A, B, 1 - 3 * A - B

import json
_CO = json.load(open(os.path.join(_HERE, "constrained-optima.json")))
REC = [(nm + ", recalibrated", AB_hno(_CO[k]["kop"], _CO[k]["kip"]), _CO[k]["mu"], _CO[k]["k1"],
        _CO[k]["k2"], _CO[k]["phi"], _CO[k]["l1max"])
       for nm, k in (("García A", "garciaA"), ("García B", "garciaB"), ("García C", "garciaC"),
                     ("Adventitia", "holz"))]
RECRES = {}
print("\nRecalibrated sets: secant ratios over the range (measured nu3^s 0.5-0.7, nu2^s 0.3-0.4)")
print(f"{'set':26s} {'dir':3s} {'V':>6s} {'W':>6s} {'nu3s min':>9s} {'nu3s max':>9s} {'nu2s min':>9s} {'nu2s max':>9s}")
for name, (A, B, C), mu, k1, k2, phi, l1max in REC:
    W = A + C
    for d, longi in (("z", True), ("th", False)):
        U, V = UV(A, B, phi, longi)
        xs, l2, l3 = path(U, V, W, k1 / mu, k2, l1max)
        m = xs > 1.02
        n3 = -np.log(l3[m]) / np.log(xs[m]); n2 = -np.log(l2[m]) / np.log(xs[m])
        print(f"{name:26s} {d:3s} {V:6.3f} {W:6.3f} {n3.min():9.3f} {n3.max():9.3f} {n2.min():9.3f} {n2.max():9.3f}")
        Ev = np.array([hr.solve_l2(x, U, V, W, np.full(NFAM, k1 / mu), np.full(NFAM, k2))[2] for x in xs[m]])
        RECRES[(name.split(",")[0], d)] = dict(V=V, W=W, n3min=n3.min(), n3max=n3.max(),
                                               Eneg=xs[m][Ev < 0].max() if (Ev < 0).any() else None)


# Values read by the manuscript (generated/secant-check.tex).
import sys
sys.path.insert(0, _HERE)
import texvals as tv
T = {}
T["sc-naux-word"] = tv.word(len(aux_sets))
T["sc-nsec-word"] = tv.word(len(sec_sets))
T["sc-lag-max"] = tv.fmt(np.ceil(100 * max(lag)) / 100, 2)
gA = [r for r in aux_pairs if r[0] == "García A (newborn)"][0]
T["sc-garciaA-lcr"] = tv.fmt(gA[3], 2)
T["sc-garciaA-lmax"] = tv.fmt(gA[6], 2)
# Gasser et al. (2006, Sec. 5.2.2) report a nearly constant thickness for this set.
assert set(L3MAX) == {"z", "th"}, L3MAX
T["sc-iliacadvkappa0226-lthree-max"] = tv.fmt(np.ceil(100 * max(L3MAX.values())) / 100, 2)
key = {"García A": "garciaA", "García B": "garciaB", "García C": "garciaC", "Adventitia": "holz"}
for (nm, d), r in RECRES.items():
    pre = f"sc-{key[nm]}-{d}"
    T[pre + "-nuthree-min"] = tv.fmt(np.floor(100 * r["n3min"]) / 100, 2)
    T[pre + "-nuthree-max"] = tv.fmt(np.ceil(100 * r["n3max"]) / 100, 2)
    T[pre + "-Eneg"] = tv.fmt(r["Eneg"], 2) if r["Eneg"] is not None else "none"
fail = [r for (nm, d), r in RECRES.items() if nm in ("García A", "Adventitia")]
T["sc-fail-nuthree-min"] = tv.fmt(np.floor(100 * min(r["n3min"] for r in fail)) / 100, 2)
T["sc-fail-nuthree-max"] = tv.fmt(np.ceil(100 * max(r["n3max"] for r in fail)) / 100, 2)
tv.emit("secant-check", T)
