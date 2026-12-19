"""Out-of-plane constant W of the fiber dispersion measured by Niestrawska et al. (2016).

Niestrawska JA, Viertler C, Regitnig P, Cohnert TU, Sommer G, Holzapfel GA, J. R. Soc.
Interface 13 (2016) 20160620, Table 2: medians of kappa_op, determined from SHG images of
seventeen human abdominal aortas, the healthy group (n = 17 in each layer).  The values
are quoted from the source.  Their kappa_op is the parameter of the HNO model (their ref.
42, Holzapfel et al. 2015), so W = (H)_33 = 1 - 2 kappa_op (Eq. W-kop).
"""
import os
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import texvals as tv

N_AORTAS = 17
KOP = {"intima": 0.484, "media": 0.487, "adv": 0.466}

W = {k: 1. - 2. * v for k, v in KOP.items()}
for k in KOP:
    print(f"  {k:7s} kappa_op = {KOP[k]:.3f}   W = {W[k]:.3f}")

T = {"ni-naorta-word": tv.word(N_AORTAS)}
for k, v in KOP.items():
    T[f"ni-kop-{k}"] = tv.fmt(v, 3)
# The stated range encloses the three values, as cr-Wrec-min/max in plot-cases.py.
T["ni-W-min"] = tv.fmt(np.floor(100 * min(W.values())) / 100, 2)
T["ni-W-max"] = tv.fmt(np.ceil(100 * max(W.values())) / 100, 2)
tv.emit('niestrawska-W', T)
