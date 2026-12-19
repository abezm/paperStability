"""Profile of the axial fit against W for the four recalibrated study cases.

The perturbation test of model-selection.py moves W with every other parameter held
fixed, so the fit degrades under any change of W, auxetic or not.  This script measures
the cost of an auxetic fit with the other parameters re-optimized, as profile-W.py does
for the control group of Laubrie et al.

W is fixed on a grid.  With C = 1 - 3A - B and W = A + C, fixing W gives B = 1 - 2A - W,
so the free vector is (mu, k1, k2, A, phi), in the HNO class of the recalibrated sets.
Each grid point stores the SSE, R2, k2 and the onset of the auxetic response over the
fitted range.  The SSE of the recalibrated set (constrained) and of the best unconstrained
optimum (ladder-results.json) are stored with them, on the same data and the same
pooled measure.

Environment:  ONLY='garciaA|holz' restricts the cases;  WPTS='0.15' restricts the grid
(timing runs);  a case already stored is resumed point by point.
"""
import os
import sys
import json
import time
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import importlib.util as iu
from scipy.optimize import differential_evolution, minimize

N_WORKERS = max(1, (os.cpu_count() or 4) // 2)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_s = iu.spec_from_file_location("hr", os.path.join(_ROOT, "hyperbolic-reduction.py"))
hr = iu.module_from_spec(_s)
_s.loader.exec_module(hr)

NFAM = 2
K2_MAX = 100.
#          mu           k1          k2              A          phi
# k1 box widened from (1, 600) kPa on 2026-10-27: profile points of groups B and C
# sat on the old upper edge and were refitted.
BOUNDS = [(1., 60.), (1., 5000.), (0.01, K2_MAX), (0., 1.), (0., 90.)]
GRID = np.round(np.arange(0.00, 0.46, 0.03), 2)


def AB_hno(kop, kip):
    A = 2 * kop * kip
    B = 2 * kop * (1 - 2 * kip)
    return A, B, 1 - 3 * A - B


# key, ladder name, data files, l1max, recalibrated set (A, B, C), mu, k1, k2, phi
# The recalibrated constants come from constrained-optimum.py.
_CO = json.load(open(os.path.join(_HERE, "constrained-optima.json")))
def _rec(k):
    c = _CO[k]
    return (AB_hno(c["kop"], c["kip"]), c["mu"], c["k1"], c["k2"], c["phi"])


CASES = [
    ("garciaA", "García A", ("exp_data/garcia12/A_L.txt", "exp_data/garcia12/A_C.txt"), 1.80,
     _rec("garciaA")),
    ("garciaB", "García B", ("exp_data/garcia12/B_L.txt", "exp_data/garcia12/B_C.txt"), 1.80,
     _rec("garciaB")),
    ("garciaC", "García C", ("exp_data/garcia12/C_L.txt", "exp_data/garcia12/C_C.txt"), 1.80,
     _rec("garciaC")),
    ("holz", "Holzapfel adv.", ("exp_data/holz15-new/long.csv", "exp_data/holz15-new/circ.csv"),
     1.50, _rec("holz")),
]
_only = os.environ.get('ONLY')
if _only:
    CASES = [c for c in CASES if c[0] in _only.split('|')]
_wpts = os.environ.get('WPTS')
if _wpts:
    GRID = np.array([float(w) for w in _wpts.split(',')])
# WADD extends the stored grid (saved and resumed like the base grid), for a case whose
# unconstrained optimum lies beyond W = 0.45.
_wadd = os.environ.get('WADD')
if _wadd:
    GRID = np.concatenate([GRID, [float(w) for w in _wadd.split(',')]])


def load(files, l1max):
    out = {}
    for lo, f in ((True, files[0]), (False, files[1])):
        d = np.loadtxt(os.path.join(_HERE, f), comments='#')
        m = d[:, 0] <= l1max
        out[lo] = (d[m, 0], d[m, 1])
    return out


def structure_ABC(A, B, C, phi, longitudinal):
    t = (0. if longitudinal else np.pi / 2) - np.radians(phi)
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C


def expand(q, W):
    mu, k1, k2, A, phi = q
    return mu, k1, k2, A, 1. - 2. * A - W, W - A, phi


def sse_ABC(mu, k1, k2, A, B, C, phi, data):
    sse, npt, ys = 0., 0, []
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    for lo, (le, se) in data.items():
        U, V, W = structure_ABC(A, B, C, phi, lo)
        try:
            _, l3, E = hr.solve_l2_vec(le, U, V, W, g, k)
        except Exception:
            return np.inf, 0, 0.
        S = E * np.sum(g * np.exp(k * E[:, None] ** 2), axis=1)
        sm = mu * (le**2 * (1 + 2 * U * S) - l3**2 * (1 + 2 * W * S))
        if not np.all(np.isfinite(sm)):
            return np.inf, 0, 0.
        sse += float(np.sum((se - sm) ** 2))
        npt += le.size
        ys.append(se)
    y = np.concatenate(ys)
    return sse, npt, float(np.sum((y - y.mean()) ** 2))


def objective(q, W, data):
    _, _, _, A, B, C, _ = expand(q, W)
    if min(A, A + B, A + C) < -1e-12:
        return 1e12
    sse, _, _ = sse_ABC(*expand(q, W), data)
    return sse if np.isfinite(sse) else 1e12


def onset_ABC(mu, k1, k2, A, B, C, phi, l1max, n=280):
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    first = None
    for lo in (True, False):
        U, V, W = structure_ABC(A, B, C, phi, lo)
        for l1 in np.linspace(1.0005, l1max, n):
            try:
                N2, N3, _, _ = hr.N2_N3(l1, U, V, W, g, k)
            except Exception:
                return 1.0
            if min(N2, N3) <= 0.:
                first = l1 if first is None else min(first, l1)
                break
    return first


LADDER = json.load(open(os.path.join(_HERE, "ladder-results.json")))


def ladder_best_sse(name, data):
    """Smallest SSE over the three unconstrained optima of bic-ladder.py."""
    best = np.inf
    for model, q in LADDER[name].items():
        q = np.array(q)
        if model == 'HGO':
            A, B = 0., 1.
        elif model == 'GHO':
            A, B = q[3], 1. - 3. * q[3]
        else:
            A, B = q[3], q[4]
        sse, _, _ = sse_ABC(q[0], q[1], q[2], A, B, 1. - 3. * A - B, q[-1], data)
        best = min(best, sse)
    return best


for key, name, files, l1max, rec in CASES:
    data = load(files, l1max)
    (rA, rB, rC), rmu, rk1, rk2, rphi = rec
    sse_rec, n, sst = sse_ABC(rmu, rk1, rk2, rA, rB, rC, rphi, data)
    sse_opt = ladder_best_sse(name, data)
    store = os.path.join(_HERE, f"profile-W-{key}.json")
    res = json.load(open(store)) if os.path.exists(store) and not _wpts else {}
    rows = res.get('rows', [])
    done = {round(r['W'], 4) for r in rows}
    print(f"\n{name}:  n={n}, l1max={l1max},  SSE rec={sse_rec:.6g}  "
          f"(W={rA + rC:.4f}),  SSE unconstrained opt={sse_opt:.6g}")
    print(f"{'W':>6s} {'SSE':>11s} {'R2':>8s} {'SSE/rec':>8s} {'k2':>7s}  verdict   [s]")
    for W in GRID:
        if round(float(W), 4) in done:
            continue
        t0 = time.time()
        r = differential_evolution(objective, BOUNDS, args=(W, data), seed=0,
                                   maxiter=120, popsize=16, tol=1e-8, polish=False,
                                   init='sobol', mutation=(0.4, 1.2), recombination=0.8,
                                   workers=N_WORKERS, updating='deferred')
        r = minimize(objective, r.x, args=(W, data), method='Nelder-Mead', bounds=BOUNDS,
                     options=dict(maxiter=3000, xatol=1e-9, fatol=1e-11))
        # Warm start from the neighboring grid point, with A clipped into the PSD box of
        # this W; a single DE seed can stop short, and the profile must not go uphill
        # only because one point converged worse than its neighbor.
        if rows:
            q0 = np.array(min(rows, key=lambda d: abs(d['W'] - W))['q'])
            q0[3] = min(q0[3], W, 1. - W)
            r2_ = minimize(objective, q0, args=(W, data), method='Nelder-Mead',
                           bounds=BOUNDS,
                           options=dict(maxiter=3000, xatol=1e-9, fatol=1e-11))
            if r2_.fun < r.fun:
                r = r2_
        par = expand(r.x, W)
        sse, _, _ = sse_ABC(*par, data)
        on = onset_ABC(*par, l1max)
        dt = time.time() - t0
        v = f"aux {on:.2f}" if on else "non-aux"
        print(f"{W:6.2f} {sse:11.6g} {1 - sse / sst:8.4f} {sse / sse_rec:8.3f} "
              f"{r.x[2]:7.3f}  {v:9s} {dt:5.0f}")
        sys.stdout.flush()
        rows.append(dict(W=float(W), sse=float(sse), r2=float(1 - sse / sst), onset=on,
                         q=[float(x) for x in r.x]))
        if not _wpts:
            with open(store, "w") as f:
                json.dump(dict(n=n, sst=sst, sse_rec=sse_rec, W_rec=rA + rC,
                               sse_opt=sse_opt, rows=sorted(rows, key=lambda d: d['W'])),
                          f, indent=1)


# ---- numbers quoted in the text, once all four cases are stored -------------------
# Best auxetic against best non-auxetic fit found, the recalibrated set counted among
# the non-auxetic fits.
KEYS = ("garciaA", "garciaB", "garciaC", "holz")
stores = {k: os.path.join(_HERE, f"profile-W-{k}.json") for k in KEYS}
if not _wpts and all(os.path.exists(p) for p in stores.values()):
    sys.path.insert(0, _HERE)
    import texvals as tv
    T, ratios, allaux = {}, {}, []
    # The recalibrated sets (constrained-optimum.py) are non-auxetic fits too and enter
    # the comparison.
    CONSTRAINED = {k: [_CO[k]["sse"]] for k in KEYS}
    print("\nbest auxetic / best non-auxetic SSE (recalibrated set included):")
    for k in KEYS:
        d = json.load(open(stores[k]))
        aux = [r for r in d['rows'] if r['onset'] is not None]
        non = [r for r in d['rows'] if r['onset'] is None]
        a = min(aux, key=lambda r: r['sse'])
        sse_non = min([d['sse_rec']] + [r['sse'] for r in non] + CONSTRAINED.get(k, []))
        ratios[k] = a['sse'] / sse_non
        assert ratios[k] < 1., f"{k}: an auxetic fit no longer beats the non-auxetic ones"
        print(f"  {k:8s} aux W={a['W']:.2f} SSE={a['sse']:.6g}  non-aux SSE={sse_non:.6g}"
              f"  ratio={ratios[k]:.3f}")
        T[f"pw-{k}-ratio"] = tv.fmt(ratios[k], 2)
        T[f"pw-{k}-auxbest-W"] = tv.fmt(a['W'], 2)
        # Last grid value of W below the first non-auxetic fit: every fit up to it is
        # auxetic.  Group C has no non-auxetic fit on the grid.
        w_non = min([r['W'] for r in non], default=np.inf)
        below = sorted(r['W'] for r in aux if r['W'] < w_non)
        assert np.allclose(below, GRID[:len(below)]), f"{k}: grid gap below W={w_non}"
        allaux.append(below[-1])
    print("fits auxetic up to W = " + ", ".join(f"{k} {w:.2f}" for k, w in zip(KEYS, allaux)))
    T["pw-ratio-min"] = tv.fmt(min(ratios.values()), 2)
    T["pw-ratio-max"] = tv.fmt(max(ratios.values()), 2)
    T["pw-allaux-Wmax"] = tv.fmt(min(allaux), 2)
    T["pw-ncases-word"] = tv.word(len(KEYS))
    # Last W of each stored grid: group B was extended (WADD) to bracket its optimum.
    wend = {k: max(r['W'] for r in json.load(open(stores[k]))['rows']) for k in KEYS}
    others = {wend[k] for k in KEYS if k != "garciaB"}
    assert len(others) == 1 and wend["garciaB"] > max(others), wend
    T["pw-Wend"] = tv.fmt(others.pop(), 2)
    T["pw-garciaB-Wend"] = tv.fmt(wend["garciaB"], 2)
    tv.emit('profile-W-cases', T)
