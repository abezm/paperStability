"""Finite-difference check of the survey.

fd-check.py compares the algebraic critical stretch with finite differences of the
equilibrium path for the sixteen set-direction pairs of the four recalibrated cases.
This script applies the same two functions, fd_l1cr (energy in the principal stretches,
complex-step derivatives, bracketed traction-free root, central differences) and
criterion_l1cr (the criterion at full precision), to every published set of the survey,
in both loading directions.
"""
import os
import io
import sys
import contextlib
import numpy as np
import importlib.util as iu

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import texvals as tv

_s = iu.spec_from_file_location("fd", os.path.join(_HERE, "fd-check.py"))
fd = iu.module_from_spec(_s); _s.loader.exec_module(fd)
_s = iu.spec_from_file_location("sv", os.path.join(_HERE, "survey.py"))
sv = iu.module_from_spec(_s)
with contextlib.redirect_stdout(io.StringIO()):
    _s.loader.exec_module(sv)

npaths, nagree, diffs = 0, 0, []
print(f"{'set':38s} {'dir':3s} {'FD':>10s} {'criterion':>10s} {'diff':>9s}")
for name, src, model, mu, k1, k2, kw, phi, l1max in sv.SETS:
    A, B, C = sv.ABC(model, **kw)
    p = dict(A=A, B=B, C=C, mu=mu, k1=k1, k2=k2, phi=phi)
    for d, beta in (('z', 0.), ('th', np.pi / 2)):
        c = fd.fd_l1cr(p, beta, l1max)
        ref = fd.criterion_l1cr(p, beta, l1max)
        npaths += 1
        if c is None and ref is None:
            nagree += 1; diff = ""
        elif c is not None and ref is not None:
            diffs.append(abs(c - ref)); nagree += abs(c - ref) < 5e-4
            diff = f"{c - ref:+.1e}"
        else:
            diff = "MISMATCH"
        cs = f"{c:.6f}" if c else "none"
        rs = f"{ref:.6f}" if ref else "none"
        print(f"{name[:38]:38s} {d:3s} {cs:>10s} {rs:>10s} {diff:>9s}")

m = max(diffs) if diffs else 0.
e = int(np.floor(np.log10(m))) if m > 0 else 0
print(f"{nagree} of {npaths} paths agree; {len(diffs)} with a critical stretch, max |diff| {m:.1e}")
tv.emit("fd-survey", {
    "fds-npaths": str(npaths),
    "fds-nagree": str(nagree),
    "fds-ncr": str(len(diffs)),
    "fds-maxdiff": f"{np.ceil(m / 10 ** e):.0f}\\times10^{{{e}}}" if m > 0 else "0",
})
