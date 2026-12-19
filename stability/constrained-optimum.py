"""Non-auxetic recalibration of the four study cases, by one procedure.

Writes the recalibrated sets of the paper.  The starting sets of the local search are
stored in recal-exact-*.json and recal-profile-results.json.

Model: HNO.  The free vector is (mu, k1, k2, W, U_z), the five combinations that the
uniaxial stress determines (paper, Sec. 3.3), with V_z = 1 - W - U_z.  H is positive
semi-definite when W, U_z and V_z are non-negative.

Constraint: min(N2, N3) >= EPS over the reported stretch range in both directions, with
N2 and N3 as in Eq. app-N.  EPS > 0 because lambda_1cr counts N = 0 as a failure
(Eq. l1cr), and an optimum with N = 0 at one stretch has no critical stretch only by
rounding.

Search: differential evolution with a penalty, on the bounds of bic-ladder.py, from
N_SEEDS seeds; Nelder-Mead from the best of these and from a stored non-auxetic set, with
the criterion refined between grid points.  The best result wins.

Writes constrained-optima.json only.  ONLY=key|key restricts the cases.
"""
import os
import json
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import importlib.util as iu
from scipy.optimize import differential_evolution, minimize, minimize_scalar

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_s = iu.spec_from_file_location("hr", os.path.join(_ROOT, "hyperbolic-reduction.py"))
hr = iu.module_from_spec(_s)
_s.loader.exec_module(hr)

NFAM = 2
EPS = 1e-3
N_SEEDS = 3
N_WORKERS = max(1, (os.cpu_count() or 4) // 2)
BOUNDS = [(1., 60.), (1., 5000.), (0.01, 100.), (0., 0.8), (0., 0.8)]
PENALTY = 1e6
STORE = os.path.join(_HERE, "constrained-optima.json")

CASES = {
    "garciaA": (("exp_data/garcia12/A_L.txt", "exp_data/garcia12/A_C.txt"), 1.80),
    "garciaB": (("exp_data/garcia12/B_L.txt", "exp_data/garcia12/B_C.txt"), 1.80),
    "garciaC": (("exp_data/garcia12/C_L.txt", "exp_data/garcia12/C_C.txt"), 1.80),
    "holz": (("exp_data/holz15-new/long.csv", "exp_data/holz15-new/circ.csv"), 1.50),
}


def load(files, l1max):
    out = {}
    for lo, f in ((True, files[0]), (False, files[1])):
        d = np.loadtxt(os.path.join(_HERE, f), comments='#')
        m = d[:, 0] <= l1max
        out[lo] = (d[m, 0], d[m, 1])
    return out


def uvw(x, lo):
    W, Uz = x[3], x[4]
    Vz = 1. - W - Uz
    return (Uz, Vz, W) if lo else (Vz, Uz, W)


def admissible(x):
    return min(x[3], x[4], 1. - x[3] - x[4]) >= 1e-6


def gk(x):
    return np.full(NFAM, x[1] / x[0]), np.full(NFAM, x[2])


def sigma1(l1v, x, lo):
    U, V, W = uvw(x, lo)
    g, k = gk(x)
    _, l3, E = hr.solve_l2_vec(l1v, U, V, W, g, k)
    S = E * np.sum(g * np.exp(k * E[:, None] ** 2), axis=1)
    return x[0] * (l1v ** 2 * (1 + 2 * U * S) - l3 ** 2 * (1 + 2 * W * S))


def sse_stats(x, data):
    sse, n, ys = 0., 0, []
    for lo, (le, se) in data.items():
        sse += float(np.sum((se - sigma1(le, x, lo)) ** 2))
        n += le.size
        ys.append(se)
    y = np.concatenate(ys)
    return sse, n, float(np.sum((y - y.mean()) ** 2))


def nmin_vec(l1, U, V, W, g, k):
    """min(N2, N3) at an array of stretches (vectorized form of hr.N2_N3)."""
    l2, l3, E = hr.solve_l2_vec(l1, U, V, W, g, k)
    ex = np.exp(k[None, :] * E[:, None] ** 2)
    S = np.sum(g[None, :] * E[:, None] * ex, axis=1)
    T = np.sum(2. * g[None, :] * (1. + 2. * k[None, :] * E[:, None] ** 2) * ex, axis=1)
    P, Q = 1. + 2. * V * S, 1. + 2. * W * S
    Pt = V * l2 ** 2 - W * l3 ** 2
    N2 = l3 ** 2 * Q + T * (U * l1 ** 2 - W * l3 ** 2) * Pt
    N3 = l2 ** 2 * P + T * (V * l2 ** 2 - U * l1 ** 2) * Pt
    return np.minimum(N2, N3)


def margin_grid(x, l1max, n=300):
    g, k = gk(x)
    grid = np.linspace(1.0, l1max, n)
    return min(float(nmin_vec(grid, *uvw(x, lo), g, k).min()) for lo in (True, False))


def margin_exact(x, l1max, n=600):
    """Smallest min(N2, N3), refined around every local minimum of the grid."""
    g, k = gk(x)
    grid = np.linspace(1.0, l1max, n)
    worst = np.inf
    for lo in (True, False):
        U, V, W = uvw(x, lo)
        v = nmin_vec(grid, U, V, W, g, k)
        worst = min(worst, float(v.min()))
        loc = [i for i in range(n)
               if (i == 0 or v[i] <= v[i - 1]) and (i == n - 1 or v[i] <= v[i + 1])]
        for i in loc:
            a, b = grid[max(i - 1, 0)], grid[min(i + 1, n - 1)]
            r = minimize_scalar(lambda t: float(nmin_vec(np.array([t]), U, V, W, g, k)[0]),
                                bounds=(a, b), method='bounded', options=dict(xatol=1e-10))
            worst = min(worst, float(r.fun))
    return worst


def objective(x, data, l1max, margin):
    if not admissible(x):
        return 1e12
    try:
        m = margin(x, l1max)
        sse, _, _ = sse_stats(x, data)
    except Exception:
        return 1e12
    if not (np.isfinite(sse) and np.isfinite(m)):
        return 1e12
    return sse if m >= EPS else sse + PENALTY * (1. + min(1., EPS - m))


def obj_grid(x, data, l1max):
    return objective(x, data, l1max, margin_grid)


def obj_exact(x, data, l1max):
    return objective(x, data, l1max, margin_exact)


def stored_start(key):
    """A non-auxetic set from the earlier searches, in (mu, k1, k2, W, U_z)."""
    if key == "garciaC":        # group C has no non-auxetic fit at fixed W
        return np.array([18.27572, 678.79559, 0.09325, 0.4116, 0.32426])
    f = {"garciaA": "recal-exact-garciaA.json", "garciaB": "recal-exact-garciaB.json",
         "holz": "recal-profile-results.json"}[key]
    d = json.load(open(os.path.join(_HERE, f)))[key]
    return np.array([d["q"][0], d["q"][1], d["q"][2], d["W"], d["Uz"]])


def onset(x, top, n=6000):
    """First stretch with min(N2, N3) <= 0 up to top, per direction."""
    g, k = gk(x)
    grid = np.linspace(1.0, top, n)
    out = {}
    for lo, nm in ((True, 'z'), (False, 'th')):
        v = nmin_vec(grid, *uvw(x, lo), g, k)
        i = np.argmax(v <= 0.)
        out[nm] = float(grid[i]) if (v <= 0.).any() else None
    return out


if __name__ == "__main__":
    only = os.environ.get('ONLY')
    keys = [k for k in CASES if not only or k in only.split('|')]
    saved = json.load(open(STORE)) if os.path.exists(STORE) else {}
    for key in keys:
        files, l1max = CASES[key]
        data = load(files, l1max)
        cands = [stored_start(key)]
        for seed in range(N_SEEDS):
            r = differential_evolution(obj_grid, BOUNDS, args=(data, l1max), seed=seed,
                                       maxiter=120, popsize=14, tol=1e-8, polish=False,
                                       init='sobol', mutation=(0.4, 1.1), recombination=0.8,
                                       workers=N_WORKERS, updating='deferred')
            print(f"{key} DE seed {seed}: {r.fun:.6g}  {np.round(r.x, 4)}", flush=True)
            cands.append(r.x)
        cands.sort(key=lambda c: obj_grid(c, data, l1max))
        # The stored set always gets a polish, whatever its rank after the seeds.
        starts = [cands[0]] + [c for c in cands[1:] if np.array_equal(c, stored_start(key))]
        best, best_f = None, np.inf
        for x0 in starts:
            x = np.array(x0, float)
            for rep in range(2):
                r = minimize(obj_exact, x, args=(data, l1max), method='Nelder-Mead',
                             bounds=BOUNDS, options=dict(maxiter=2500, xatol=1e-8, fatol=1e-7))
                x = r.x
                print(f"{key} NM pass {rep + 1}: {r.fun:.6g}", flush=True)
            if r.fun < best_f:
                best, best_f = x, r.fun
        assert best_f < PENALTY, f"{key}: no feasible set"
        sse, n, sst = sse_stats(best, data)
        W, Uz = best[3], best[4]
        Vz = 1. - W - Uz
        g, k = gk(best)
        fine = min(float(nmin_vec(np.linspace(1.0, l1max, 20000), *uvw(best, lo), g, k).min())
                   for lo in (True, False))
        # Point of the one-parameter family with kappa_ip = 0: A = 0, B = 1 - W.
        phi = 0.5 * np.degrees(np.arccos((Uz - Vz) / (1. - W)))
        saved[key] = dict(mu=float(best[0]), k1=float(best[1]), k2=float(best[2]), W=float(W),
                          Uz=float(Uz), Vz=float(Vz), kop=float((1. - W) / 2.), kip=0.,
                          phi=float(phi), sse=sse, n=n, sst=sst, r2=1. - sse / sst, l1max=l1max,
                          eps=EPS, margin=margin_exact(best, l1max), fine=fine,
                          onset_to_3=onset(best, 3.0))
        print(f"{key}: SSE={sse:.6g} R2={1 - sse / sst:.4f} W={W:.4f} Uz={Uz:.4f} "
              f"Vz={Vz:.4f} margin={saved[key]['margin']:.3g} fine={fine:.3g} "
              f"onset to 3: {saved[key]['onset_to_3']}", flush=True)
        with open(STORE, "w") as f:
            json.dump(saved, f, indent=1)
