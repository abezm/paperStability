"""Axial fit and robustness of the four recalibrated (non-auxetic) sets.

Each set is scored on the digitized data with the pooled R^2 of both loading
directions; bic-ladder.py reads these values and reports the cost of the
non-auxetic constraint against the unconstrained optimum of the same data.

A sensitivity analysis follows: each parameter is perturbed by +/-10% about the
recalibrated optimum and we report the induced change in SSE and, more to the
point, whether the set stays non-auxetic.  A criterion that is only satisfied on a
knife edge would be useless in practice.
"""
import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import importlib.util as iu

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_s = iu.spec_from_file_location("hr", os.path.join(_ROOT, "hyperbolic-reduction.py"))
hr = iu.module_from_spec(_s)
_s.loader.exec_module(hr)

NFAM = 2


def structure(A, B, C, phi, longitudinal):
    t = (0. if longitudinal else np.pi / 2) - np.radians(phi)
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C


def sigma1(l1v, mu, k1, k2, A, B, C, phi, longitudinal):
    U, V, W = structure(A, B, C, phi, longitudinal)
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    out = []
    for l1 in l1v:
        try:
            l2, l3, E = hr.solve_l2(l1, U, V, W, g, k)
            S = float(np.sum(hr.Sh_i(np.full(NFAM, E), g, k)))
            out.append(mu * (l1**2 * (1 + 2 * U * S) - l3**2 * (1 + 2 * W * S)))
        except Exception:
            out.append(np.nan)
    return np.array(out)


def auxetic(mu, k1, k2, A, B, C, phi, l1max):
    """Does the set turn auxetic anywhere up to l1max, in either direction?"""
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    for lo in (True, False):
        U, V, W = structure(A, B, C, phi, lo)
        for l1 in np.linspace(1.001, l1max, 600):
            try:
                N2, N3, _, _ = hr.N2_N3(l1, U, V, W, g, k)
                if min(N2, N3) <= 0.:
                    return True
            except Exception:
                return True
    return False


def load(case, direction):
    """Return (lambda_1, sigma_1[kPa]) for a study case."""
    if case.startswith('G'):
        f = os.path.join(_HERE, 'exp_data/garcia12',
                         f"{case[-1]}_{'L' if direction else 'C'}.txt")
        d = np.loadtxt(f, comments='#')
    else:
        f = os.path.join(_HERE, 'exp_data/holz15-new',
                         'long.csv' if direction else 'circ.csv')
        d = np.loadtxt(f, comments='#')
    return d[:, 0], d[:, 1]


# case, l1max, (reported: mu k1 k2 A B phi), (recalibrated: ...), p_reported, model
#
# p_reported is NOT the same for every case, and getting it wrong would rig the
# comparison.  García et al. fit the HGO model: A = C = 0 and B = 1 are structural
# constants they never fit, so they spend only mu, k1, k2, phi  ->  p = 4.
# Holzapfel et al. used their own non-symmetric dispersion model (HNO), but took
# kappa_op, kappa_ip and the fiber angle from histology of a comparable tissue and
# held them fixed; the source fitted mu, k1 and k2 only (p = 3).  The recalibration
# frees the structure (p = 6).  See holz-fixed-structure.py for the fit with the
# histological structure held fixed.
# The recalibrated García sets are given at full precision (A = 2 kop kip,
# B = 2 kop (1 - 2 kip) from the fitted kop, kip of plot-cases.py).  The rounded
# values of Table recal put group C at |V - W| = 0.0015 instead of 5e-4 and are not
# the sets whose verdict the paper reports.
import json
_CO = json.load(open(os.path.join(_HERE, 'constrained-optima.json')))


def _rec(key):
    # Recalibrated set: constrained-optimum.py, the point of the family with A = 0.
    c = _CO[key]
    A, B = 2 * c['kop'] * c['kip'], 2 * c['kop'] * (1 - 2 * c['kip'])
    return (c['mu'], c['k1'], c['k2'], A, B, c['phi'])


CASES = [
    ("García A", 1.80, (21.97,   3.01, 0.767, 0.000, 1.000, 63.67), _rec('garciaA'), 4, 'HGO'),
    ("García B", 1.80, (37.20,  14.09, 3.475, 0.000, 1.000, 43.88), _rec('garciaB'), 4, 'HGO'),
    ("García C", 1.80, (24.66,  45.06, 5.328, 0.000, 1.000, 42.19), _rec('garciaC'), 4, 'HGO'),
    ("Holzapfel adv.", 1.50, (10.07,  5.89, 21.62, 2 * 0.493 * 0.116, 2 * 0.493 * (1 - 2 * 0.116), 42.01),
                             _rec('holz'), 3, 'HNO'),
]
PNAMES = ['mu', 'k1', 'k2', 'A', 'B', 'phi']


def pooled(case, pars, l1max):
    """SSE, SST, n pooled over both loading directions."""
    mu, k1, k2, A, B, phi = pars
    C = 1. - 3. * A - B
    sse = sst = 0.
    npt = 0
    ally = []
    for lo in (True, False):
        le, se = load(case, lo)
        m = le <= l1max
        le, se = le[m], se[m]
        sm = sigma1(le, mu, k1, k2, A, B, C, phi, lo)
        ok = np.isfinite(sm)
        sse += float(np.sum((se[ok] - sm[ok]) ** 2))
        npt += int(ok.sum())
        ally.append(se[ok])
    y = np.concatenate(ally)
    sst = float(np.sum((y - y.mean()) ** 2))
    return sse, sst, npt


def ic(sse, n, p):
    aic = n * np.log(sse / n) + 2 * p
    aicc = aic + (2 * p * (p + 1)) / (n - p - 1) if n - p - 1 > 0 else np.nan
    bic = n * np.log(sse / n) + p * np.log(n)
    return aic, aicc, bic


# Only the recalibrated sets are scored.  The cost of the constraint is measured
# against the unconstrained optimum of bic-ladder.py, which reads RES from the output.
print("=" * 96)
print("AXIAL FIT OF THE RECALIBRATED (NON-AUXETIC) SETS")
print("=" * 96)
print(f"{'case':16s} {'p':>2s} {'n':>4s} {'SSE':>10s} {'R2':>7s}")
print("-" * 96)
RES = {}
for case, l1max, rep, rec, p_rep, model in CASES:
    sse, sst, n = pooled(case, rec, l1max)
    r2 = 1 - sse / sst
    RES[case] = (6, n, sse, r2)
    print(f"{case:16s} {6:2d} {n:4d} {sse:10.1f} {r2:7.4f}")
print("-" * 96)

# ----------------------------------------------------------------- sensitivity
print("\n" + "=" * 96)
print("SENSITIVITY: perturb each recalibrated parameter by +/-10%.")
print("Reported is the relative change in SSE and whether the set stays non-auxetic.")
print("=" * 96)
print(f"{'case':16s} " + " ".join(f"{p:>12s}" for p in PNAMES))
print("-" * 96)
FLIPS = {}
for case, l1max, rep, rec, p_rep, model in CASES:
    sse0, sst0, n0 = pooled(case, rec, l1max)
    cells, flips = [], []
    for j in range(6):
        worst, flip = 0., False
        for f in (0.9, 1.1):
            q = list(rec)
            q[j] = rec[j] * f
            s, _, _ = pooled(case, q, l1max)
            worst = max(worst, abs(s - sse0) / sse0)
            mu, k1, k2, A, B, phi = q
            if auxetic(mu, k1, k2, A, B, 1. - 3. * A - B, phi, l1max):
                flip = True
        cells.append(f"{100*worst:9.1f}% {'AUX' if flip else '   '}")
        if flip:
            flips.append(PNAMES[j])
    print(f"{case:16s} " + " ".join(cells))
    FLIPS[case] = flips
    if flips:
        print(f"{'':16s}   -> a 10% change in {', '.join(flips)} turns it auxetic")
print("-" * 96)
print("\n'AUX' marks a perturbation that makes the set auxetic within its own range;")
print("a blank means the non-auxetic verdict survives the perturbation.")

# Why the fragile ones are fragile: the criterion says so in advance.
print("\n" + "=" * 96)
print("MARGIN OF EACH RECALIBRATED SET FROM THE V = W MANIFOLD (Corollary V=W)")
print("=" * 96)
print(f"{'case':16s} {'W':>8s} {'min|V-W|':>10s}   verdict robust to +/-10%?")
MARGIN = {}
print("-" * 96)
for case, l1max, rep, rec, p_rep, model in CASES:
    mu, k1, k2, A, B, phi = rec
    C = 1. - 3. * A - B
    W = A + C
    dv = []
    for lo in (True, False):
        U, V, _ = structure(A, B, C, phi, lo)
        dv.append(abs(V - W))
    print(f"{case:16s} {W:8.4f} {min(dv):10.4f}")
    MARGIN[case] = min(dv)
print("-" * 96)
print(f"""
Reading.  The two sets whose non-auxetic verdict does NOT survive a 10% perturbation
are the two the criterion flags in advance:

  * García C sits at min|V - W| = {MARGIN['García C']:.4f}, i.e. essentially ON the manifold V = W,
    where by Corollary V=W the response is exactly neutral (nu_2 = nu_3 = 1/2).  A
    verdict obtained on that manifold is a verdict obtained on a knife edge, and any
    perturbation of B or phi pushes it off.

  * The structural constant A is the strongest single lever on the criterion, because
    tr H = 1 forces C = 1 - 3A - B and hence W = 1 - 2A - B: a change in A moves W at
    TWICE its own rate.  That is why A is the parameter that flips the Holzapfel set.

Practical consequence.  A non-auxetic verdict should be reported together with W and
min|V - W|.  One obtained at |V - W| ~ 0, or with a large A, is not robust to the
parameter uncertainty of a typical calibration, and a constrained recalibration ought
to target a margin rather than the boundary itself.""")


# ------------------------------------------- identified combinations
# The axial stress and the criterion depend on the structure tensor only through
# (U, V, W) in each direction, and the circumferential direction interchanges U and V.
# With U + V + W = 1 the data see two combinations, W = 1 - 2A - B and
# U_z = A + B cos^2(phi).  (A, B, phi) with the same (W, U_z) give the SAME stress and
# the SAME verdict.  First check this exactly, then perturb the identified
# combinations (mu, k1, k2, W, U_z) instead of (A, B, phi).
def to_ABphi(W, Uz, phi):
    """(A, B) on the family through (W, U_z) at a fixed angle phi."""
    c2 = np.cos(np.radians(phi)) ** 2
    A = (Uz - (1. - W) * c2) / (1. - 2. * c2)
    return A, 1. - W - 2. * A

def admissible(A, B, W):
    return A >= 0. and A + B >= 0. and W >= 0.

def family_point(W, Uz, phi0):
    """An admissible (A, B, phi) with the given (W, U_z), phi0 first.  Every point of
    the family gives the same stress and verdict, so the choice of phi is immaterial."""
    for ph in [phi0] + list(np.arange(1., 90., 1.)):
        if abs(np.cos(np.radians(ph)) ** 2 - 0.5) < 1e-3:
            continue
        a, b = to_ABphi(W, Uz, ph)
        if admissible(a, b, W):
            return a, b, ph
    return None

print("\n" + "=" * 96)
print("FAMILY CHECK: other points (A, B, phi) with the same W and U_z")
print("=" * 96)
WUZ, FAM, FLIPS2 = {}, {}, {}
for case, l1max, rep, rec, p_rep, model in CASES:
    mu, k1, k2, A, B, phi = rec
    W = 1. - 2. * A - B
    Uz = A + B * np.cos(np.radians(phi)) ** 2
    WUZ[case] = (W, Uz)
    sse0, _, _ = pooled(case, rec, l1max)
    aux0 = auxetic(mu, k1, k2, A, B, 1. - 3. * A - B, phi, l1max)
    devs, phis = [], []
    for ph in np.arange(5., 86., 5.):
        if abs(np.cos(np.radians(ph)) ** 2 - 0.5) < 1e-3:
            continue
        a, b = to_ABphi(W, Uz, ph)
        if not admissible(a, b, W):
            continue
        s1, _, _ = pooled(case, (mu, k1, k2, a, b, ph), l1max)
        same = auxetic(mu, k1, k2, a, b, 1. - 3. * a - b, ph, l1max) == aux0
        devs.append(abs(s1 - sse0) / sse0); phis.append(ph)
        assert same, (case, ph)
    FAM[case] = (min(phis), max(phis), max(devs))
    print(f"{case:16s} W={W:.4f} U_z={Uz:.4f}  phi in [{min(phis):.0f}, {max(phis):.0f}] deg:"
          f" max |dSSE|/SSE = {max(devs):.1e}, verdict unchanged")

print("\n" + "=" * 96)
print("SENSITIVITY OF THE IDENTIFIED COMBINATIONS: mu, k1, k2, W, U_z by +/-10%")
print("=" * 96)
QN = ['mu', 'k1', 'k2', 'W', 'U_z']
for case, l1max, rep, rec, p_rep, model in CASES:
    mu, k1, k2, A, B, phi = rec
    W, Uz = WUZ[case]
    sse0, _, _ = pooled(case, rec, l1max)
    cells, flips = [], []
    for j in range(5):
        worst, flip = 0., False
        for f in (0.9, 1.1):
            q = [mu, k1, k2, W, Uz]
            q[j] *= f
            pt = family_point(q[3], q[4], phi)
            if pt is None:          # no admissible structure tensor: not a candidate set
                continue
            a, b, ph = pt
            s1, _, _ = pooled(case, (q[0], q[1], q[2], a, b, ph), l1max)
            worst = max(worst, abs(s1 - sse0) / sse0)
            if auxetic(q[0], q[1], q[2], a, b, 1. - 3. * a - b, ph, l1max):
                flip = True
        cells.append(f"{100*worst:9.1f}% {'AUX' if flip else '   '}")
        if flip:
            flips.append(QN[j])
    FLIPS2[case] = flips
    print(f"{case:16s} " + " ".join(cells))

# Smallest change of W or U_z alone (the other held, mu, k1, k2 fixed) that turns the
# set auxetic, with the SSE at that point relative to the recalibrated SSE.
print("\nSMALLEST CHANGE OF W OR U_z THAT FLIPS THE VERDICT (search over +/-40%)")
FLIPMIN, FLIPDIR = {}, {}


def onset(mu, k1, k2, A, B, phi, lo, l1max):
    """First stretch with min(N2, N3) <= 0 in one direction, or None."""
    from scipy.optimize import brentq
    U, V, W = structure(A, B, 1. - 3. * A - B, phi, lo)
    g, k = np.full(NFAM, k1 / mu), np.full(NFAM, k2)
    f = lambda x: min(hr.N2_N3(x, U, V, W, g, k)[:2])
    xs = np.linspace(1.0005, l1max, 600)
    v = [f(x) for x in xs]
    i = next((i for i, y in enumerate(v) if y <= 0.), None)
    if i is None:
        return None
    return xs[0] if i == 0 else brentq(f, xs[i - 1], xs[i], xtol=1e-9)


def half_width(mu, k1, k2, A, B, phi, lo, l1):
    """Delta = P Q / (T |V - W|) on the equilibrium path (Eq. bounds_l1)."""
    U, V, W = structure(A, B, 1. - 3. * A - B, phi, lo)
    g, k = np.full(NFAM, k1 / mu), np.full(NFAM, k2)
    l2, l3, E = hr.solve_l2(l1, U, V, W, g, k)
    Ev = np.full(NFAM, E)
    P, Q = hr.PQ(Ev, V, W, g, k)
    return float(P * Q / (np.sum(hr.T_i(Ev, g, k)) * abs(V - W)))


_d = np.geomspace(1e-4, 0.4, 120)      # the sets lie near the boundary of the criterion
fs = sorted(np.r_[1. - _d, 1. + _d], key=lambda x: abs(x - 1))
for case, l1max, rep, rec, p_rep, model in CASES:
    mu, k1, k2, A, B, phi = rec
    W, Uz = WUZ[case]
    sse0, _, _ = pooled(case, rec, l1max)
    res = []
    for j in (0, 1):
        best = None
        for f in fs:
            q = [W, Uz]; q[j] *= f
            pt = family_point(q[0], q[1], phi)
            if pt is None:
                continue
            a, b, ph = pt
            if auxetic(mu, k1, k2, a, b, 1. - 3. * a - b, ph, l1max):
                s1, _, _ = pooled(case, (mu, k1, k2, a, b, ph), l1max)
                best = (f - 1., s1 / sse0)
                if j == 0:
                    # where the reversed verdict fails, and how the band changes there
                    d = {}
                    for lo, nm in ((True, 'z'), (False, 'th')):
                        d[nm] = dict(cr=onset(mu, k1, k2, a, b, ph, lo, l1max),
                                     vmw0=float(np.subtract(*structure(A, B, 1 - 3 * A - B, phi, lo)[1:])),
                                     vmw1=float(np.subtract(*structure(a, b, 1 - 3 * a - b, ph, lo)[1:])))
                    first = min((n for n in d if d[n]['cr'] is not None), key=lambda n: d[n]['cr'])
                    lo1, x1 = first == 'z', d[first]['cr']
                    d['first'] = first
                    d['delta0'] = half_width(mu, k1, k2, A, B, phi, lo1, x1)
                    d['delta1'] = half_width(mu, k1, k2, a, b, ph, lo1, x1)
                    FLIPDIR[case] = d
                break
        res.append(best)
    FLIPMIN[case] = res
    print(f"{case:16s} " + " | ".join(
        f"{n}: {100*r[0]:+.1f}%  SSE x{r[1]:.1f}" if r else f"{n}: none" for n, r in zip(("W", "U_z"), res)))

# ---- numbers quoted in the text ------------------------------------------------
import texvals as tv

KEY = {"García A": "garciaA", "García B": "garciaB", "García C": "garciaC",
       "Holzapfel adv.": "holz"}
T = {}
for case, (p, n, sse, r2) in RES.items():
    k = KEY[case]
    T[f"ms-{k}-rec-Rtwo"], T[f"ms-{k}-n"] = tv.fmt(r2, 4), str(n)
    T[f"ms-{k}-flips"] = ", ".join(FLIPS[case]) if FLIPS[case] else "none"
    T[f"ms-{k}-margin"] = tv.fmt(MARGIN[case], 4)
T["ms-nrobust-word"] = tv.word(sum(not f for f in FLIPS.values()))
for case in RES:
    k = KEY[case]
    W, Uz = WUZ[case]
    T[f"ms-{k}-W"], T[f"ms-{k}-Uz"] = tv.fmt(W, 4), tv.fmt(Uz, 4)
    T[f"ms-{k}-fam-phimin"], T[f"ms-{k}-fam-phimax"] = tv.fmt(FAM[case][0], 0), tv.fmt(FAM[case][1], 0)
    T[f"ms-{k}-flipstwo"] = ", ".join(FLIPS2[case]) if FLIPS2[case] else "none"
T["ms-fam-maxdev"] = f"{max(v[2] for v in FAM.values()):.0e}"
T["ms-nrobusttwo-word"] = tv.word(sum(not f for f in FLIPS2.values()))
for case in RES:
    k = KEY[case]
    for n, r in zip(("W", "Uz"), FLIPMIN[case]):
        T[f"ms-{k}-flip{n}"] = f"{100*r[0]:+.2g}" if r else "none"
        T[f"ms-{k}-flip{n}-sse"] = f"{r[1]:.2f}" if r else "none"
for case, l1max, rep, rec, p_rep, model in CASES:
    mu, k1, k2, A, B, phi = rep
    T[f"ms-{KEY[case]}-rep-W"] = tv.fmt(abs(1. - 2. * A - B), 4)
    T[f"ms-{KEY[case]}-rep-Uz"] = tv.fmt(A + B * np.cos(np.radians(phi)) ** 2, 4)
for case, d in FLIPDIR.items():
    k = KEY[case]
    T[f"ms-{k}-flipW-first"] = {'z': 'longitudinal', 'th': 'circumferential'}[d['first']]
    for nm in ('z', 'th'):
        T[f"ms-{k}-flipW-{nm}-cr"] = tv.fmt(d[nm]['cr'], 2) if d[nm]['cr'] else "none"
        T[f"ms-{k}-flipW-{nm}-VmWzero"] = tv.fmt(d[nm]['vmw0'], 3)
        T[f"ms-{k}-flipW-{nm}-VmWone"] = tv.fmt(d[nm]['vmw1'], 3)
    T[f"ms-{k}-flipW-Deltazero"] = tv.fmt(d['delta0'], 2)
    T[f"ms-{k}-flipW-Deltaone"] = tv.fmt(d['delta1'], 2)
    print(case, d)
T["ms-flip-sse-min"] = f"{min(r[1] for v in FLIPMIN.values() for r in v if r):.1f}"
T["ms-flip-pct-min"] = f"{min(abs(100*r[0]) for v in FLIPMIN.values() for r in v if r):.0f}"
tv.emit('model-selection', T)
