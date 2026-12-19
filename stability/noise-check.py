"""Cost of the non-auxetic constraint against the scatter of the data.

The paper reports the cost of the constraint as a loss of R^2.  This script puts that
cost in stress units and sets it against the scatter that the sources report:
  RMSE      root mean squared residual [kPa] of the best unconstrained optimum
            (bic-ladder) and of the recalibrated set (model-selection), recovered
            from the generated R^2 and the total sum of squares of the same data;
  SE        standard error of the group means of Garcia-Herrera et al. (2012),
            read from their Figure 5, from which the data files were digitized;
  SD        standard deviation between specimens, given at every stretch in the
            control-group data of Laubrie et al. (2023).
The R^2 in the generated files carry four decimals, so the RMSE here are good to about
2 percent, enough for the one decimal quoted in the text.
"""
import os
import re
import glob
import math
import numpy as np
import texvals as tv

_HERE = os.path.dirname(os.path.abspath(__file__))
T0 = {}
for f in glob.glob(os.path.join(_HERE, '../stab2-latex/generated/*.tex')):
    T0.update(dict(re.findall(r"\\csname v@([^\\]+)\\endcsname\{([^}]*)\}", open(f).read())))

# Same files and fitted ranges as bic-ladder.py.
CASES = [
    ("garciaA", ("exp_data/garcia12/A_L.txt", "exp_data/garcia12/A_C.txt"), 1.80),
    ("garciaB", ("exp_data/garcia12/B_L.txt", "exp_data/garcia12/B_C.txt"), 1.80),
    ("garciaC", ("exp_data/garcia12/C_L.txt", "exp_data/garcia12/C_C.txt"), 1.80),
    ("holz", ("exp_data/holz15-new/long.csv", "exp_data/holz15-new/circ.csv"), 1.50),
    ("laubrie", ("exp_data/joan/CTL-long.mea", "exp_data/joan/CTL-circ.mea"), 1.50),
]

# Half-length of the standard-error bar at the last point of the longitudinal curve,
# read from Figure 5(a) of Garcia-Herrera et al. (2012) rendered at 600 dpi, with
# 50 kPa ticks overlaid on the calibrated axes; reading uncertainty about 10 kPa.
SE_END = {"garciaB": 60, "garciaC": 160}


def load(files, l1max):
    s, sd = [], []
    for f in files:
        d = np.loadtxt(os.path.join(_HERE, f), comments='#')
        m = d[:, 0] <= l1max
        s.append(d[m, 1])
        if d.shape[1] > 2:
            sd.append(d[m, 2])
    return np.concatenate(s), (np.concatenate(sd) if sd else None)


T = {}
print(f"{'case':8s} {'n':>4s} {'RMSE u':>7s} {'RMSE c':>7s} {'SSE c/u':>8s}")
ratios = []
for k, files, l1max in CASES:
    s, sd = load(files, l1max)
    n = len(s)
    sst = ((s - s.mean()) ** 2).sum()
    rmse = lambda r2: math.sqrt((1. - r2) * sst / n)
    r2u = max(float(T0[f"ld-{k}-{c}-Rtwo"]) for c in ("HGO", "GHO", "GST"))
    T[f"nc-{k}-n"] = str(n)
    T[f"nc-{k}-lmax"] = tv.fmt(l1max, 2)
    T[f"nc-{k}-rmse-u"] = tv.fmt(rmse(r2u), 1)
    if f"ms-{k}-rec-Rtwo" in T0:
        r2c = float(T0[f"ms-{k}-rec-Rtwo"])
        ratios.append((1. - r2c) / (1. - r2u))
        T[f"nc-{k}-rmse-c"] = tv.fmt(rmse(r2c), 1)
        print(f"{k:8s} {n:4d} {rmse(r2u):7.2f} {rmse(r2c):7.2f} {ratios[-1]:8.2f}")
    else:
        print(f"{k:8s} {n:4d} {rmse(r2u):7.2f}")
    if sd is not None:
        # Laubrie: RMSE increase of the best auxetic point of the W profile over the
        # optimum, from the profile SSE (plot-profile-W.py).
        d_aux = float(T0["pf-auxbest-drmse"])
        T[f"nc-{k}-sd-median"] = tv.fmt(np.median(sd), 1)
        T[f"nc-{k}-drmse-aux"] = tv.fmt(d_aux, 3)
        print(f"   SD between specimens: median {np.median(sd):.2f}, max {sd.max():.2f} kPa;"
              f" RMSE increase over the verdict range {d_aux:.3f} kPa")
for k, v in SE_END.items():
    T[f"nc-{k}-se-end"] = str(v)
# Last stretch of the longitudinal curve of group C, below the end of the range.
T["nc-garciaC-lend-z"] = tv.fmt(np.loadtxt(os.path.join(_HERE, "exp_data/garcia12/C_L.txt"), comments='#')[:, 0].max(), 2)
T["nc-sse-ratio-min"] = tv.fmt(min(ratios), 1)
T["nc-sse-ratio-max"] = tv.fmt(max(ratios), 1)
tv.emit("noise-check", T)
