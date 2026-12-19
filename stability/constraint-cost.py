"""Cost of the non-auxetic constraint in the axial fit, from stored results only.

No fit is run here.  For each recalibrated case the best constrained SSE is set against
the best unconstrained SSE of the ladder (bic-ladder.py), on the same data and the same
pooled measure:

  all four cases       constrained-optima.json (constrained-optimum.py), the sets of
                       Table recal

n, SST and the unconstrained SSE come from profile-W-<key>.json (profile-W-cases.py).
Writes generated/constraint-cost.tex only.
"""
import os
import sys
import json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import texvals as tv


def jl(name):
    return json.load(open(os.path.join(_HERE, name)))


_CO = jl("constrained-optima.json")
CON = {k: _CO[k]["sse"] for k in ("garciaA", "garciaB", "garciaC", "holz")}
T, ratio, dr2, delta = {}, {}, {}, {}
print(f"{'case':8s} {'n':>4s} {'SSE u':>10s} {'SSE c':>10s} {'ratio':>6s} {'dR2':>8s} "
      f"{'RMSE u':>7s} {'RMSE c':>7s}  source of the constrained SSE")
for k in ("garciaA", "garciaB", "garciaC", "holz"):
    p = jl(f"profile-W-{k}.json")
    n, sst, su = p["n"], p["sst"], p["sse_opt"]
    sc = CON[k]
    src = "constrained-optima.json"
    assert sc >= su * (1 - 1e-9), f"{k}: constrained fit better than unconstrained"
    ratio[k], dr2[k] = sc / su, (sc - su) / sst
    # delta = n ln(SSE/SSE_opt): the BIC difference at an equal number of parameters
    delta[k] = n * np.log(sc / su)
    ru, rc = np.sqrt(su / n), np.sqrt(sc / n)
    print(f"{k:8s} {n:4d} {su:10.6g} {sc:10.6g} {ratio[k]:6.3f} {dr2[k]:8.5f} "
          f"{ru:7.2f} {rc:7.2f}  {src}")
    T[f"cc-{k}-ratio"] = tv.fmt(ratio[k], 2)
    T[f"cc-{k}-dRtwo"] = tv.fmt(dr2[k], 4)
    T[f"cc-{k}-rmse-u"] = tv.fmt(ru, 2)
    T[f"cc-{k}-rmse-c"] = tv.fmt(rc, 2)
    T[f"cc-{k}-delta"] = tv.fmt(delta[k], 1)
EX = ("garciaA", "garciaB", "garciaC", "holz")
T["cc-ratio-min"] = tv.fmt(min(ratio[k] for k in EX), 2)
T["cc-ratio-max"] = tv.fmt(max(ratio[k] for k in EX), 2)
T["cc-dRtwo-min"] = tv.fmt(min(dr2[k] for k in EX), 4)
T["cc-dRtwo-max"] = tv.fmt(max(dr2[k] for k in EX), 4)
T["cc-delta-min"] = tv.fmt(min(delta[k] for k in EX), 1)
T["cc-delta-max"] = tv.fmt(max(delta[k] for k in EX), 1)
# Lower limit of min(N2, N3) in the search, and the diagonal of H of the recalibrated sets.
T["cc-eps"] = f"10^{{{int(np.round(np.log10(_CO['garciaA']['eps'])))}}}"
T["cc-holz-margin"] = tv.fmt(_CO["holz"]["margin"], 2)
_diag = [_CO[k][c] for k in CON for c in ("Uz", "Vz", "W")]
T["cc-diag-min"] = tv.fmt(np.floor(100 * min(_diag)) / 100, 2)
T["cc-diag-max"] = tv.fmt(np.ceil(100 * max(_diag)) / 100, 2)

# ---- Rows "HNO, constrained" of Table 3 (tab:ladder) -----------------
# No fit.  The stored unconstrained optima of ladder-results.json (bic-ladder.py) are
# evaluated on the same data with the same forward model, and the stored constrained SSE
# of constrained-optima.json is put on the same footing: q, R2, NRMSE, BIC and W exactly
# as in bic-ladder.py.  The functions below are copied from bic-ladder.py, which cannot
# be imported because it runs on import.
import importlib.util as _iu
_ROOT = os.path.dirname(_HERE)
_s = _iu.spec_from_file_location("hr", os.path.join(_ROOT, "hyperbolic-reduction.py"))
hr = _iu.module_from_spec(_s)
_s.loader.exec_module(hr)
NFAM = 2
_AB = {'HGO': lambda q: (0.0, 1.0), 'GHO': lambda q: (q[3], 1. - 3. * q[3]),
       'GST': lambda q: (q[3], q[4])}
P_BIC = {'HGO': 4, 'GHO': 5, 'GST': 5}


def _structure(model, q, longitudinal):
    A, B = _AB[model](q)
    C, phi = 1. - 3. * A - B, q[-1]
    t = (0. if longitudinal else np.pi / 2) - np.radians(phi)
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C


def _sigma1(l1v, model, q, longitudinal):
    mu, k1, k2 = q[0], q[1], q[2]
    U, V, W = _structure(model, q, longitudinal)
    g = np.full(NFAM, k1 / mu)
    k = np.full(NFAM, k2)
    _, l3, E = hr.solve_l2_vec(l1v, U, V, W, g, k)
    S = E * np.sum(g * np.exp(k * E[:, None] ** 2), axis=1)
    return mu * (l1v**2 * (1 + 2 * U * S) - l3**2 * (1 + 2 * W * S))


def _load(files, l1max):
    out = {}
    for lo, f in ((True, files[0]), (False, files[1])):
        d = np.loadtxt(os.path.join(_HERE, f), comments='#')
        m = d[:, 0] <= l1max
        out[lo] = (d[m, 0], d[m, 1])
    return out


def _sse(model, q, data):
    sse, npt = 0., 0
    for lo, (le, se) in data.items():
        sse += float(np.sum((se - _sigma1(le, model, q, lo)) ** 2))
        npt += le.size
    return sse, npt


_LAD = jl("ladder-results.json")
_CASES = {"garciaA": ("García A", ("exp_data/garcia12/A_L.txt", "exp_data/garcia12/A_C.txt"), 1.80),
          "garciaB": ("García B", ("exp_data/garcia12/B_L.txt", "exp_data/garcia12/B_C.txt"), 1.80),
          "garciaC": ("García C", ("exp_data/garcia12/C_L.txt", "exp_data/garcia12/C_C.txt"), 1.80),
          "holz": ("Holzapfel adv.", ("exp_data/holz15-new/long.csv",
                                      "exp_data/holz15-new/circ.csv"), 1.50)}
print(f"\n{'case':8s} {'model':12s} {'q':>2s} {'n':>4s} {'R2':>7s} {'NRMSE':>7s} {'BIC':>9s} "
      f"{'dBIC':>6s} {'W':>6s}")
for k, (case, files, l1max) in _CASES.items():
    data = _load(files, l1max)
    rng = np.ptp(np.concatenate([s for _, s in data.values()]))
    bics = {}
    for model in ('HGO', 'GHO', 'GST'):
        q = np.array(_LAD[case][model])
        sse, n = _sse(model, q, data)
        bics[model] = n * np.log(sse / n) + P_BIC[model] * np.log(n)
    c = _CO[k]
    sse, n, sst = c["sse"], c["n"], c["sst"]
    assert n == sum(le.size for le, _ in data.values()), f"{k}: n differs from the data"
    qc = 5                          # mu, k1, k2, W and U_z, as for the unconstrained HNO
    r2 = 1 - sse / sst
    nrmse = 100 * np.sqrt(sse / n) / rng
    bic = n * np.log(sse / n) + qc * np.log(n)
    dbic = bic - min(bics.values())
    for model in ('HGO', 'GHO', 'GST'):
        print(f"{k:8s} {model:12s} {P_BIC[model]:2d} {n:4d} {'':7s} {'':7s} "
              f"{bics[model]:9.2f} {bics[model] - min(bics.values()):6.1f}")
    print(f"{k:8s} {'constrained':12s} {qc:2d} {n:4d} {r2:7.4f} {nrmse:6.2f}% {bic:9.2f} "
          f"{dbic:6.1f} {c['W']:6.3f}")
    T[f"cc-{k}-q"] = str(qc)
    T[f"cc-{k}-Rtwo"] = tv.fmt(r2, 4)
    T[f"cc-{k}-nrmse"] = tv.fmt(nrmse, 2)
    T[f"cc-{k}-W"] = tv.fmt(c["W"], 3)
    T[f"cc-{k}-dBIC"] = tv.fmt(dbic, 1)
tv.emit("constraint-cost", T)
