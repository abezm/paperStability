"""A nested-model ladder: does the data itself ask for the dispersion parameters?

The HNO class is larger than HGO and GHO, and the recalibration also imposes the
non-auxetic constraint.  To separate the two effects, three nested models are fitted to
the same data by the same global optimiser, with NO stability requirement anywhere:

    HGO   p = 4    A = 0, B = 1, C = 0            (fibres perfectly aligned)
    GHO   p = 5    A = kappa, B = 1 - 3 kappa, C = 0   (transversely isotropic dispersion)
    GST   p = 6    A, B free, C = 1 - 3A - B      (non-symmetric dispersion)

Every model spends mu, k1, k2 and phi in addition.  The only constraint imposed is
the physical admissibility of the structure tensor, H positive semi-definite.

Two questions are then answered from one table:

  1. Does the data justify the dispersion parameters?  If BIC falls as the ladder is
     climbed, the extra freedom is earned and the recalibration in the paper is not
     overfitting: it is the model the data wanted.
  2. Where does an unconstrained optimiser land?  The criterion is evaluated on each
     optimum AFTER the fit, never inside it.  If the unconstrained optimum of the
     richer models is auxetic, that is the paper's thesis demonstrated without any
     thumb on the scale.
"""
import os
import sys
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import importlib.util as iu
from scipy.optimize import differential_evolution, minimize

# Leave headroom: taking every core makes the machine unusable for anything else.
N_WORKERS = max(1, (os.cpu_count() or 4) // 2)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_s = iu.spec_from_file_location("hr", os.path.join(_ROOT, "hyperbolic-reduction.py"))
hr = iu.module_from_spec(_s)
_s.loader.exec_module(hr)

NFAM = 2
N_SEEDS = 3

# The k2 box was (0.01, 30) until 2026-10-24, when the Holzapfel HGO optimum was found
# sitting on the upper edge; it was widened and that case refitted.  Every other stored
# optimum lies inside the old box and is therefore an optimum of the wider one as well.
K2_MAX = 100.
# The k1 box was (1, 600) kPa until 2026-10-27, when the García B GST optimum was found
# on the upper edge; it was widened and that case refitted.  Every other stored optimum
# has k1 below 180 kPa, inside the old box.
K1_MAX = 5000.

# model -> (free parameter names, bounds, how to build A and B)
MODELS = {
    'HGO': (['mu', 'k1', 'k2', 'phi'],
            [(1., 60.), (1., K1_MAX), (0.01, K2_MAX), (0., 90.)],
            lambda q: (0.0, 1.0)),
    'GHO': (['mu', 'k1', 'k2', 'kappa', 'phi'],
            [(1., 60.), (1., K1_MAX), (0.01, K2_MAX), (0., 1. / 3.), (0., 90.)],
            lambda q: (q[3], 1. - 3. * q[3])),
    'GST': (['mu', 'k1', 'k2', 'A', 'B', 'phi'],
            [(1., 60.), (1., K1_MAX), (0.01, K2_MAX), (0., 1.), (-1., 1.), (0., 90.)],
            lambda q: (q[3], q[4])),
}


# Parameters counted in the BIC.  GST has six free parameters, but the axial data of the
# two coaxial directions determine the structure tensor only through W and U_z (paper,
# Sec. 3.3), the same two combinations as GHO; one GST parameter is not identifiable.
P_BIC = {'HGO': 4, 'GHO': 5, 'GST': 5}


def expand(model, q):
    """(mu, k1, k2, A, B, C, phi) from the model's free parameter vector."""
    A, B = MODELS[model][2](q)
    phi = q[-1]
    return q[0], q[1], q[2], A, B, 1. - 3. * A - B, phi


def psd(model, q):
    _, _, _, A, B, C, _ = expand(model, q)
    return min(A, A + B, A + C) >= -1e-12


def structure(model, q, longitudinal):
    _, _, _, A, B, C, phi = expand(model, q)
    t = (0. if longitudinal else np.pi / 2) - np.radians(phi)
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C


def sigma1(l1v, model, q, longitudinal):
    mu, k1, k2 = q[0], q[1], q[2]
    U, V, W = structure(model, q, longitudinal)
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    try:
        _, l3, E = hr.solve_l2_vec(l1v, U, V, W, g, k)
    except Exception:
        return np.full(l1v.size, np.nan)
    S = E * np.sum(g * np.exp(k * E[:, None] ** 2), axis=1)
    return mu * (l1v**2 * (1 + 2 * U * S) - l3**2 * (1 + 2 * W * S))


def onset(model, q, l1max, n=280):
    mu, k1, k2 = q[0], q[1], q[2]
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    first = None
    for lo in (True, False):
        U, V, W = structure(model, q, lo)
        for l1 in np.linspace(1.0005, l1max, n):
            try:
                N2, N3, _, _ = hr.N2_N3(l1, U, V, W, g, k)
            except Exception:
                return 1.0
            if min(N2, N3) <= 0.:
                first = l1 if first is None else min(first, l1)
                break
    return first


def sse_stats(model, q, data):
    sse, npt, ys = 0., 0, []
    for lo, (le, se) in data.items():
        sm = sigma1(le, model, q, lo)
        if not np.all(np.isfinite(sm)):
            return np.inf, 0, 0.
        sse += float(np.sum((se - sm) ** 2))
        npt += le.size
        ys.append(se)
    y = np.concatenate(ys)
    return sse, npt, float(np.sum((y - y.mean()) ** 2))


def objective(q, model, data):
    if not psd(model, q):
        return 1e12
    sse, _, _ = sse_stats(model, q, data)
    return sse if np.isfinite(sse) else 1e12


def embed(model, q_lower):
    """Optimum of the model one rung below, written in this model's parameters.
    GHO with kappa = 0 is HGO, and GST with A = kappa, B = 1 - 3 kappa is GHO, so the
    embedded point scores exactly the lower optimum and the ladder cannot go downhill."""
    if model == 'GHO':
        return np.array([q_lower[0], q_lower[1], q_lower[2], 0., q_lower[3]])
    if model == 'GST':
        return np.array([q_lower[0], q_lower[1], q_lower[2], q_lower[3],
                         1. - 3. * q_lower[3], q_lower[4]])
    return None


def fit(model, data, q_lower=None):
    bounds = MODELS[model][1]
    best, best_sse = None, np.inf
    q0 = embed(model, q_lower) if q_lower is not None else None
    if q0 is not None:
        # Warm start from the nested optimum: without it differential evolution can
        # stop short and report a richer model fitting worse than the one it contains.
        best, best_sse = q0, objective(q0, model, data)
        r = minimize(objective, q0, args=(model, data), method='Nelder-Mead',
                     bounds=bounds,
                     options=dict(maxiter=4000, xatol=1e-9, fatol=1e-11))
        if r.fun < best_sse:
            best, best_sse = r.x, r.fun
    for seed in range(N_SEEDS):
        r = differential_evolution(objective, bounds, args=(model, data), seed=seed,
                                   maxiter=140, popsize=18, tol=1e-8, polish=False,
                                   init='sobol', mutation=(0.4, 1.2), recombination=0.8,
                                   workers=N_WORKERS, updating='deferred')
        # Bounds must be passed: Nelder-Mead ignores the box otherwise and the polish
        # walks out of it, into k2 < 0, which is not a stiffening fibre model.
        r = minimize(objective, r.x, args=(model, data), method='Nelder-Mead',
                     bounds=bounds,
                     options=dict(maxiter=4000, xatol=1e-9, fatol=1e-11))
        if r.fun < best_sse:
            best, best_sse = r.x, r.fun
    return best


def load(files, l1max):
    out = {}
    for lo, f in ((True, files[0]), (False, files[1])):
        # The holz15-new .csv files are WHITESPACE-delimited despite the extension;
        # passing delimiter=',' makes numpy choke on the first row.
        d = np.loadtxt(os.path.join(_HERE, f), comments='#')
        m = d[:, 0] <= l1max
        out[lo] = (d[m, 0], d[m, 1])
    return out


ALL_CASES = [
    ("García A", ("exp_data/garcia12/A_L.txt", "exp_data/garcia12/A_C.txt"), 1.80),
    ("García B", ("exp_data/garcia12/B_L.txt", "exp_data/garcia12/B_C.txt"), 1.80),
    ("García C", ("exp_data/garcia12/C_L.txt", "exp_data/garcia12/C_C.txt"), 1.80),
    ("Holzapfel adv.", ("exp_data/holz15-new/long.csv", "exp_data/holz15-new/circ.csv"), 1.50),
    ("Laubrie, control", ("exp_data/joan/CTL-long.mea", "exp_data/joan/CTL-circ.mea"), 1.50),
]
# ONLY= lets a crashed run be resumed without redoing the cases that finished.
_only = os.environ.get('ONLY')
CASES = [c for c in ALL_CASES if not _only or c[0] in _only.split('|')]
KEY = {"García A": "garciaA", "García B": "garciaB", "García C": "garciaC",
       "Holzapfel adv.": "holz", "Laubrie, control": "laubrie"}

# Every optimum is stored at full precision as soon as its case finishes, so a crash
# loses one case at most, and the table and the text are generated from the stored
# optima.  REFIT=1 discards the store; otherwise stored cases are not refitted.
import json
STORE = os.path.join(_HERE, "ladder-results.json")
saved = {}
if os.path.exists(STORE) and not os.environ.get('REFIT'):
    with open(STORE) as f:
        saved = json.load(f)

print("=" * 100)
print("NESTED-MODEL LADDER.  Global fits, NO stability requirement anywhere.")
print("The criterion is evaluated on each optimum AFTER the fit, never inside it.")
print("=" * 100)
print(f"{'case':17s} {'model':5s} {'p':>2s} {'n':>4s} {'R2':>7s} {'NRMSE':>7s} "
      f"{'BIC':>8s} {'dBIC':>7s} {'W':>6s}  unconstrained optimum is")
print("-" * 100)

ROWS = {}
for case, files, l1max in CASES:
    data = load(files, l1max)
    if case not in saved:
        q, qs = None, {}
        for model in ('HGO', 'GHO', 'GST'):
            q = fit(model, data, q)
            qs[model] = [float(x) for x in q]
        saved[case] = qs
        with open(STORE, "w") as f:
            json.dump(saved, f, indent=1, ensure_ascii=False)
    prev_bic = None
    for model in ('HGO', 'GHO', 'GST'):
        q = np.array(saved[case][model])
        sse, n, sst = sse_stats(model, q, data)
        p = P_BIC[model]
        r2 = 1 - sse / sst
        nrmse = 100 * np.sqrt(sse / n) / np.ptp(np.concatenate([s for _, s in data.values()]))
        bic = n * np.log(sse / n) + p * np.log(n)
        d = f"{bic - prev_bic:+7.1f}" if prev_bic is not None else "      -"
        prev_bic = bic
        _, _, _, A, B, C, phi = expand(model, q)
        on = onset(model, q, l1max)
        verdict = f"AUXETIC at {on:.2f}" if on else "non-auxetic"
        print(f"{case:17s} {model:5s} {p:2d} {n:4d} {r2:7.4f} {nrmse:6.2f}% "
              f"{bic:8.1f} {d} {A+C:6.3f}  {verdict}")
        Uz, Vz, _ = structure(model, q, True)
        print(f"{'':17s}   mu={q[0]:.3f} k1={q[1]:.3f} k2={q[2]:.4f} A={A:.4f} B={B:.4f} "
              f"C={C:.4f} phi={phi:.2f}  Uz={Uz:.4f} Uth={Vz:.4f}  SSE={sse:.6g}")
        ROWS[(case, model)] = dict(p=p, r2=r2, nrmse=nrmse, bic=bic, W=A + C, on=on,
                                   k2=q[2], sse=sse)
        sys.stdout.flush()
    print("-" * 100)

print("""
dBIC is measured against the model one rung below.  A negative value means the extra
parameter earns its keep: the data itself asks for the dispersion.  The final column
is the verdict of the criterion on the unconstrained optimum, computed after the fit.
""")

# ---- numbers quoted in the text: only once every case is in the store -------------
if all(c in saved for c, _, _ in ALL_CASES) and len(CASES) == len(ALL_CASES):
    import texvals as tv
    T = {}
    # Search box of the caption of Table 3, read from MODELS: mu, k1, k2 and the angle
    # share the same bounds in the three classes.
    _b = MODELS['HGO'][1]
    assert all(MODELS[m][1][:3] == _b[:3] and MODELS[m][1][-1] == _b[-1] for m in MODELS)
    for _n, (_lo, _hi) in zip(('mu', 'kone', 'ktwo', 'phi'), _b):
        T[f"ld-bnd-{_n}-min"], T[f"ld-bnd-{_n}-max"] = f"{_lo:g}", f"{_hi:g}"
    naux = npref = nfloor = 0
    for case, _, _ in ALL_CASES:
        k = KEY[case]
        best = min(ROWS[(case, m)]['bic'] for m in ('HGO', 'GHO', 'GST'))
        for m in ('HGO', 'GHO', 'GST'):
            r = ROWS[(case, m)]
            pre = f"ld-{k}-{m}"
            T[pre + "-p"] = str(r['p'])
            T[pre + "-Rtwo"] = tv.fmt(r['r2'], 4)
            T[pre + "-nrmse"] = tv.fmt(r['nrmse'], 2)
            T[pre + "-W"] = tv.fmt(r['W'], 3)
            T[pre + "-dBIC"] = tv.fmt(r['bic'] - best, 1)
            T[pre + "-ktwo"] = tv.fmt(r['k2'], 2)
            T[pre + "-verdict"] = (f"auxetic at {tv.fmt(r['on'], 2)}" if r['on']
                                   else "non-auxetic")
            naux += r['on'] is not None
            nfloor += r['k2'] < MODELS[m][1][2][0] + 1e-3
        mbest = min(('HGO', 'GHO', 'GST'), key=lambda m: ROWS[(case, m)]['bic'])
        npref += ROWS[(case, mbest)]['on'] is not None
        T[f"ld-{k}-best"] = mbest
    # Optima of different classes with the same SSE are one fit (the larger class fell
    # back on the nested optimum); they are counted once.
    nd = nda = ndfloor = 0
    for case, _, _ in ALL_CASES:
        seen = []
        for m in ('HGO', 'GHO', 'GST'):
            r = ROWS[(case, m)]
            if any(abs(r['sse'] - s) <= 1e-6 * s for s in seen):
                continue
            seen.append(r['sse'])
            nd += 1
            nda += r['on'] is not None
            ndfloor += r['k2'] < MODELS[m][1][2][0] + 1e-3
    T["ld-ndistinct-word"] = tv.word(nd)
    T["ld-ndistinct-aux-word"] = tv.word(nda)
    T["ld-ncoinc-word"] = tv.word(3 * len(ALL_CASES) - nd)
    T["ld-ndistinct-floor-word"] = tv.word(ndfloor)
    T["ld-ncases-word"] = tv.word(len(ALL_CASES))
    T["ld-nopt-word"] = tv.word(3 * len(ALL_CASES))
    T["ld-naux-word"] = tv.word(naux)
    T["ld-npref-aux-word"] = tv.word(npref)
    T["ld-nktwo-floor-word"] = tv.word(nfloor)
    T["ld-nHGO-aux-word"] = tv.word(sum(ROWS[(c, 'HGO')]['on'] is not None
                                        for c, _, _ in ALL_CASES))
    # Cost of the non-auxetic constraint: the best unconstrained R2 of the ladder against
    # the R2 of the set recalibrated under the constraint (model-selection.py), on the
    # same data and the same pooled measure.
    ms = tv.read('model-selection')
    costs = []
    for case, k in (("García A", "garciaA"), ("García B", "garciaB"),
                    ("García C", "garciaC"), ("Holzapfel adv.", "holz")):
        if f"ms-{k}-rec-Rtwo" not in ms:
            continue
        best = max(ROWS[(case, m)]['r2'] for m in ('HGO', 'GHO', 'GST'))
        c = best - float(ms[f"ms-{k}-rec-Rtwo"])
        T[f"ld-{k}-cost"] = tv.fmt(c, 4)
        costs.append(c)
    if costs:
        T["ld-cost-min"] = tv.fmt(min(costs), 4)
        T["ld-cost-max"] = tv.fmt(max(costs), 4)
    tv.emit('bic-ladder', T)
