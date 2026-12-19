"""Is W identified by the axial data, or invisible to it?

This script measures it for the control group of Laubrie et al. (2023).  W is fixed on a
grid; for each value, every OTHER parameter is re-optimised freely (mu, k1, k2, and the
direction along which A and B may move while holding A + C = W).  The resulting profile SSE(W) is the likelihood profile of W:

    a sharp minimum  ->  W is identified by the axial data;
    a flat valley    ->  W is unidentified.

Parametrisation.  With C = 1 - 3A - B and W = A + C, we have W = 1 - 2A - B, hence

        B = 1 - 2A - W,

so fixing W leaves A as the only free structural parameter, and B follows.  The free
vector is therefore (mu, k1, k2, A, phi), with W held.
"""
import os
import sys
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
L1MAX = 1.50

#          mu           k1          k2          A          phi
#
# K2_FLOOR guards against a degenerate corner.  With k2 free the optimiser drives it to
# the lower bound on every point of the profile: over lambda_1 <= 1.5 the Laubrie data
# simply do not ask for exponential stiffening, and the fibre law collapses to one that
# is linear in the invariant.  The profile must be shown to survive outside that corner,
# so the script is run twice: once with k2 free (K2_FLOOR = 0.01) and once with k2 held
# away from it (K2_FLOOR = 1.0, bracketing the published value of 1.625).
K2_FLOOR = float(os.environ.get('K2_FLOOR', '0.01'))
BOUNDS = [(1., 60.), (1., 600.), (K2_FLOOR, 30.), (0., 1.), (0., 90.)]


def expand(q, W):
    mu, k1, k2, A, phi = q
    B = 1. - 2. * A - W          # forced by tr H = 1 and A + C = W
    C = W - A
    return mu, k1, k2, A, B, C, phi


def psd(q, W):
    _, _, _, A, B, C, _ = expand(q, W)
    return min(A, A + B, A + C) >= -1e-12


def structure(q, W, longitudinal):
    _, _, _, A, B, C, phi = expand(q, W)
    t = (0. if longitudinal else np.pi / 2) - np.radians(phi)
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C


def sse_stats(q, W, data):
    mu, k1, k2 = q[0], q[1], q[2]
    sse, npt, ys = 0., 0, []
    for lo, (le, se) in data.items():
        U, V, Wl = structure(q, W, lo)
        g = np.full(NFAM, k1 / mu)
        k = np.full(NFAM, k2)
        try:
            _, l3, E = hr.solve_l2_vec(le, U, V, Wl, g, k)
        except Exception:
            return np.inf, 0, 0.
        S = E * np.sum(g * np.exp(k * E[:, None] ** 2), axis=1)
        sm = mu * (le**2 * (1 + 2 * U * S) - l3**2 * (1 + 2 * Wl * S))
        if not np.all(np.isfinite(sm)):
            return np.inf, 0, 0.
        sse += float(np.sum((se - sm) ** 2))
        npt += le.size
        ys.append(se)
    y = np.concatenate(ys)
    return sse, npt, float(np.sum((y - y.mean()) ** 2))


def objective(q, W, data):
    if not psd(q, W):
        return 1e12
    sse, _, _ = sse_stats(q, W, data)
    return sse if np.isfinite(sse) else 1e12


def load(group):
    out = {}
    for lo, tag in ((True, 'long'), (False, 'circ')):
        d = np.loadtxt(os.path.join(_HERE, 'exp_data/joan', f'{group}-{tag}.mea'),
                       comments='#')
        m = d[:, 0] <= L1MAX
        out[lo] = (d[m, 0], d[m, 1])
    return out


def onset(q, W):
    mu, k1, k2 = q[0], q[1], q[2]
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    first = []                      # first failure in each loading direction
    for lo in (True, False):
        U, V, Wl = structure(q, W, lo)
        for l1 in np.linspace(1.0005, L1MAX, 260):
            try:
                N2, N3, _, _ = hr.N2_N3(l1, U, V, Wl, g, k)
            except Exception:
                first.append(1.0)
                break
            if min(N2, N3) <= 0.:
                first.append(l1)
                break
    return min(first) if first else None


data = load('CTL')

print("=" * 86)
print("PROFILE LIKELIHOOD OF W:  fix W, re-optimise everything else, freely.")
print("=" * 86)
print("If SSE(W) has a sharp minimum, W is identified by the axial data.")
print(f"k2 floor for this run: {K2_FLOOR}\n")
print(f"{'W':>6s} {'SSE':>10s} {'R2':>8s} {'NRMSE':>7s} {'k2':>7s}  verdict of the criterion")
print("-" * 86)

rows = []
for W in np.arange(0.00, 0.42, 0.03):
    r = differential_evolution(objective, BOUNDS, args=(W, data), seed=0,
                               maxiter=120, popsize=16, tol=1e-8, polish=False,
                               init='sobol', mutation=(0.4, 1.2), recombination=0.8,
                               workers=N_WORKERS, updating='deferred')
    r = minimize(objective, r.x, args=(W, data), method='Nelder-Mead', bounds=BOUNDS,
                 options=dict(maxiter=3000, xatol=1e-9, fatol=1e-11))
    sse, n, sst = sse_stats(r.x, W, data)
    r2 = 1 - sse / sst
    nrmse = 100 * np.sqrt(sse / n) / np.ptp(np.concatenate([s for _, s in data.values()]))
    on = onset(r.x, W)
    v = f"AUXETIC at {on:.2f}" if on else "non-auxetic"
    print(f"{W:6.2f} {sse:10.1f} {r2:8.4f} {nrmse:6.2f}% {r.x[2]:7.3f}  {v}")
    rows.append((W, sse, r2, on, nrmse, float(r.x[2]), [float(v) for v in r.x]))
    sys.stdout.flush()

print("-" * 86)
# Stored for plot-profile-W.py, which draws the figure and emits the numbers of the text.
import json
with open(os.path.join(_HERE, f"profile-W-k2floor-{K2_FLOOR:g}.json"), "w") as f:
    json.dump([dict(W=float(w), sse=float(e), r2=float(q), onset=o, nrmse=float(nr), k2=k, x=x)
               for w, e, q, o, nr, k, x in rows], f, indent=1)
best = min(rows, key=lambda t: t[1])
worst_in_range = max(rows, key=lambda t: t[1])
print(f"\nbest W = {best[0]:.2f}  (SSE = {best[1]:.1f}, R2 = {best[2]:.4f})")
print(f"SSE varies by a factor of {worst_in_range[1] / best[1]:.1f} across the range of W.")
aux = [r for r in rows if r[3] is not None]
if aux:
    print(f"auxetic for W <= {max(r[0] for r in aux):.2f};  non-auxetic above it.")
print("""
Reading.  A large SSE variation means the axial data DOES see W, and constraining it
is not free.  A small one means it does not, and the paper's premise holds.""")
