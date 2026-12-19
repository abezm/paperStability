"""Global optimum of the unconstrained calibration of the data of Laubrie et al. (2023).

The unconstrained problem:

    minimise   SSE(mu, k1, k2, A, B, phi)   pooled over both loading directions,
               over lambda_1 <= 1.50 (the range on which the hyperelastic response
               of the source holds alone),
    subject to ONLY the physical admissibility of the structure tensor,
               H positive semi-definite  <=>  min(A, A+B, A+C) >= 0,  C = 1-3A-B.

No stability requirement of any kind is imposed.  The criterion of the paper is
never consulted inside the objective; it is evaluated afterwards, on the answer.

Method: differential evolution (Storn-Price) from N_RESTARTS independent seeds,
each polished by Nelder-Mead.  Reporting the spread across restarts is the point:
it shows whether the basin the optimiser lands in is an accident of initialisation.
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
L1MAX = 1.50
N_RESTARTS = 6
PNAMES = ['mu', 'k1', 'k2', 'A', 'B', 'phi']

#        mu [kPa]     k1 [kPa]      k2         A         B          phi [deg]
BOUNDS = [(1., 60.), (1., 600.), (0.01, 30.), (0., 1.), (-1., 1.), (0., 90.)]


def unpack(p):
    mu, k1, k2, A, B, phi = p
    return mu, k1, k2, A, B, 1. - 3. * A - B, phi


def psd(p):
    """H is a legitimate structure tensor iff its eigenvalues A, A+B, A+C are >= 0."""
    _, _, _, A, B, C, _ = unpack(p)
    return min(A, A + B, A + C) >= -1e-12


def structure(p, longitudinal):
    _, _, _, A, B, C, phi = unpack(p)
    t = (0. if longitudinal else np.pi / 2) - np.radians(phi)
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C


def sigma1(l1v, p, longitudinal):
    mu, k1, k2 = p[0], p[1], p[2]
    U, V, W = structure(p, longitudinal)
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    try:
        _, l3, E = hr.solve_l2_vec(l1v, U, V, W, g, k)
    except Exception:
        return np.full(l1v.size, np.nan)
    S = E * np.sum(g * np.exp(k * E[:, None] ** 2), axis=1)
    return mu * (l1v**2 * (1 + 2 * U * S) - l3**2 * (1 + 2 * W * S))


def onset(p, n=300):
    """First stretch at which the criterion fails, in either direction; None if never."""
    mu, k1, k2 = p[0], p[1], p[2]
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    first = None
    for lo in (True, False):
        U, V, W = structure(p, lo)
        for l1 in np.linspace(1.0005, L1MAX, n):
            try:
                N2, N3, _, _ = hr.N2_N3(l1, U, V, W, g, k)
            except Exception:
                return 1.0
            if min(N2, N3) <= 0.:
                first = l1 if first is None else min(first, l1)
                break
    return first


def load(group):
    out = {}
    for lo, tag in ((True, 'long'), (False, 'circ')):
        d = np.loadtxt(os.path.join(_HERE, 'exp_data/joan', f'{group}-{tag}.mea'),
                       comments='#')
        m = d[:, 0] <= L1MAX
        out[lo] = (d[m, 0], d[m, 1])
    return out


def sse_stats(p, data):
    sse, npt, ys = 0., 0, []
    for lo, (le, se) in data.items():
        sm = sigma1(le, p, lo)
        if not np.all(np.isfinite(sm)):
            return np.inf, 0, 0.
        sse += float(np.sum((se - sm) ** 2))
        npt += le.size
        ys.append(se)
    y = np.concatenate(ys)
    return sse, npt, float(np.sum((y - y.mean()) ** 2))


def objective(p, data):
    """The unconstrained objective.  PSD is physics, not stability."""
    if not psd(p):
        return 1e12
    sse, _, _ = sse_stats(p, data)
    return sse if np.isfinite(sse) else 1e12


def report(tag, p, data):
    sse, n, sst = sse_stats(p, data)
    r2 = 1 - sse / sst
    rmse = np.sqrt(sse / n)
    ys = np.concatenate([se for _, se in data.values()])
    nrmse = 100 * rmse / np.ptp(ys)
    mu, k1, k2, A, B, C, phi = unpack(p)
    W = A + C
    on = onset(p)
    print(f"  {tag:22s} R2={r2:.4f}  NRMSE={nrmse:5.2f}%  W={W:.3f}  "
          f"-> {('AUXETIC at l1=%.2f' % on) if on else 'non-auxetic'}")
    print(f"  {'':22s} mu={mu:6.2f} k1={k1:7.2f} k2={k2:6.2f} "
          f"A={A:6.3f} B={B:7.3f} C={C:7.3f} phi={phi:5.2f}")
    return dict(r2=r2, nrmse=nrmse, W=W, onset=on, sse=sse, p=np.array(p))


data = load('CTL')
npts = sum(le.size for le, _ in data.values())

print("=" * 92)
print("GLOBAL OPTIMUM OF THE UNCONSTRAINED PROBLEM")
print("=" * 92)
print(f"Data: Laubrie et al. (2023), control group, {npts} points, "
      f"lambda_1 <= {L1MAX}")
print(f"Optimiser: differential evolution, {N_RESTARTS} independent seeds, "
      f"Nelder-Mead polish")
print("Only constraint: H positive semi-definite.  NO stability requirement.\n")

print("--- the published set, for reference")
published = [13.266, 53.472, 1.625, 0.285, 1 - 3 * 0.285, 56.881]
report("published (GHO)", published, data)

print(f"\n--- {N_RESTARTS} independent global searches, unconstrained")
runs = []
import json
STORE = os.path.join(_HERE, "global-unconstrained-results.json")
stored = json.load(open(STORE)) if os.path.exists(STORE) and not os.environ.get('REFIT') else None
for seed in range(N_RESTARTS):
    if stored is not None:
        runs.append(report(f"seed {seed}", np.array(stored[seed]), data))
        continue
    r = differential_evolution(objective, BOUNDS, args=(data,), seed=seed,
                               maxiter=140, popsize=18, tol=1e-8, polish=False,
                               init='sobol', mutation=(0.4, 1.2), recombination=0.8,
                               workers=N_WORKERS, updating='deferred')
    # BOUNDS MUST BE PASSED: Nelder-Mead silently ignores the box otherwise, and the
    # polish walks straight out of it.  k2 < 0 is not a stiffening fibre model at all
    # (it makes exp(k E^2) decay), and Proposition 2 requires k_i > 0.
    r = minimize(objective, r.x, args=(data,), method='Nelder-Mead', bounds=BOUNDS,
                 options=dict(maxiter=4000, xatol=1e-9, fatol=1e-11))
    runs.append(report(f"seed {seed}", r.x, data))
    sys.stdout.flush()

if stored is None:
    with open(STORE, "w") as f:
        json.dump([[float(x) for x in d['p']] for d in runs], f, indent=1)
best = min(runs, key=lambda d: d['sse'])
aux = [r for r in runs if r['onset'] is not None]

print("\n" + "=" * 92)
print("VERDICT")
print("=" * 92)
print(f"  global optimum found: R2 = {best['r2']:.4f}, NRMSE = {best['nrmse']:.2f}%, "
      f"W = {best['W']:.3f}")
print(f"  -> {('AUXETIC at lambda_1 = %.2f' % best['onset']) if best['onset'] else 'NON-AUXETIC'}")
print(f"\n  of the {N_RESTARTS} independent searches, {len(aux)} landed on an auxetic set.")
if aux:
    print(f"  their W ranges over [{min(r['W'] for r in aux):.3f}, "
          f"{max(r['W'] for r in aux):.3f}]")
print(f"\n  best UNCONSTRAINED R2 = {best['r2']:.4f}")
print(f"  published (GHO)   R2 = {report('', published, data)['r2']:.4f}  "
      "<- the sound fit, for comparison")


# ---- numbers quoted in the text ------------------------------------------------
import texvals as tv
U_z = []
for d in runs:
    mu, k1, k2, A, B, C, phi = unpack(d['p'])
    U_z.append(A + B * np.cos(np.radians(phi)) ** 2)
    print(f"  seed: A={A:.3f} B={B:.3f} phi={phi:.1f}  W={A + C:.4f}  U_z={U_z[-1]:.4f}")
P = np.array([d['p'] for d in runs])
Ws = np.array([d['W'] for d in runs])
r2s = np.array([d['r2'] for d in runs])
fl = lambda x, nd: tv.fmt(np.floor(x * 10 ** nd) / 10 ** nd, nd)
ce = lambda x, nd: tv.fmt(np.ceil(x * 10 ** nd) / 10 ** nd, nd)
tv.emit('global-unconstrained-fit', {
    'gu-nrestarts-word': tv.word(len(runs)),
    'gu-A-min': fl(P[:, 3].min(), 2), 'gu-A-max': ce(P[:, 3].max(), 2),
    'gu-B-min': fl(P[:, 4].min(), 2), 'gu-B-max': ce(P[:, 4].max(), 2),
    'gu-phi-min': f"{np.floor(P[:, 5].min()):.0f}", 'gu-phi-max': f"{np.ceil(P[:, 5].max()):.0f}",
    'gu-W': tv.fmt(np.median(Ws), 3), 'gu-W-spread': f"{Ws.max() - Ws.min():.1e}",
    'gu-W-same3': "yes" if len({tv.fmt(w, 3) for w in Ws}) == 1 else "no",
    'gu-Rtwo': tv.fmt(np.median(r2s), 4),
    'gu-Rtwo-same4': "yes" if len({tv.fmt(r, 4) for r in r2s}) == 1 else "no",
    'gu-Uz-min': tv.fmt(min(U_z), 3), 'gu-Uz-max': tv.fmt(max(U_z), 3),
    # the two searches farthest apart in A, quoted as an example of the free family
    **{f'gu-ex{tag}-{name}': val
       for tag, i in (('lo', int(P[:, 3].argmin())), ('hi', int(P[:, 3].argmax())))
       for name, val in (('A', tv.fmt(P[i, 3], 2)), ('B', tv.fmt(P[i, 4], 3)),
                         ('phi', tv.fmt(P[i, 5], 0)), ('W', tv.fmt(Ws[i], 3)),
                         ('Uz', tv.fmt(U_z[i], 3)))},
})
