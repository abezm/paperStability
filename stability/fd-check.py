"""Finite-difference critical stretches for Table criterion, by the previous practice.

The criterion of the paper gives lambda_1cr algebraically (Eq. N-equil, computed in
plot-cases.py).  Section 'Agreement with the critical stretches obtained by finite
differences' claims that it reproduces the values obtained by numerical
differentiation of the equilibrium path.  This script supplies those values, from a
computation that shares nothing with the reduction:

  * the strain energy is written directly in the principal stretches, with each fibre
    family at its own angle t = beta -/+ phi (no coaxial collapse is assumed);
  * the partial derivatives dW/dlambda_k are taken by complex step on that energy
    (no P, Q, S or T);
  * the traction-free condition lambda_2 W_2 - lambda_3 W_3 = 0, with
    lambda_3 = 1/(lambda_1 lambda_2), is solved for lambda_2 by bracketing, following
    the path from the previous stretch (no closed form, no Phi);
  * dlambda_2/dlambda_1 and dlambda_3/dlambda_1 are central differences of that path.

The response is non-auxetic while both slopes are negative (Eq. stab).  The first
stretch at which either slope reaches zero is located on a grid and refined by
bisection on the finite-difference slope.  The result is compared with the cr-*-lcr
values that plot-cases.py wrote from the criterion.
"""
import os

import json
import numpy as np
from scipy.optimize import brentq
import texvals as tv

_HERE = os.path.dirname(os.path.abspath(__file__))
NFAM = 2


def _AB(**kw):
    # Same mapping as plot-cases.py: (kop, kip) -> A, B, C of the structure tensor.
    A = 2 * kw['kop'] * kw['kip']
    B = 2 * kw['kop'] * (1 - 2 * kw['kip'])
    return dict(A=A, B=B, C=1. - 3. * A - B,
                mu=kw['mu'], k1=kw['k1'], k2=kw['k2'], phi=kw['phi'])


def _rec(key):
    # Recalibrated set: constrained-optimum.py, at full precision.
    c = json.load(open(os.path.join(_HERE, 'constrained-optima.json')))[key]
    return _AB(kop=c['kop'], kip=c['kip'], k1=c['k1'], mu=c['mu'], k2=c['k2'], phi=c['phi'])


# Reported sets, copied from CASES in plot-cases.py, and recalibrated sets.
SETS = {
    'garciaA': (_AB(kop=0.5, kip=0.0, k1=3.011, mu=21.972, k2=0.7667, phi=63.67),
                _rec('garciaA'), 1.8),
    'garciaB': (_AB(kop=0.5, kip=0.0, k1=14.085, mu=37.202, k2=3.4752, phi=43.88),
                _rec('garciaB'), 1.8),
    'garciaC': (_AB(kop=0.5, kip=0.0, k1=45.055, mu=24.655, k2=5.3279, phi=42.19),
                _rec('garciaC'), 1.8),
    'holz':    (_AB(kop=0.493, kip=0.116, k1=5.89, mu=10.07, k2=21.62, phi=42.01),
                _rec('holz'), 1.5),
}


def energy(lam, p, beta):
    """Normalized strain energy W/mu, two families at t = beta - phi and beta + phi."""
    l1, l2, l3 = lam
    A, B, C = p['A'], p['B'], p['C']
    g, k = p['k1'] / p['mu'], p['k2']
    I1 = l1 ** 2 + l2 ** 2 + l3 ** 2
    w = 0.5 * (I1 - 3.)
    for t in (beta - np.radians(p['phi']), beta + np.radians(p['phi'])):
        I4 = l1 ** 2 * np.cos(t) ** 2 + l2 ** 2 * np.sin(t) ** 2
        E = A * (I1 - 3.) + B * (I4 - 1.) + C * (l3 ** 2 - 1.)
        w = w + g / (2. * k) * (np.exp(k * E * E) - 1.)
    return w


def dW(lam, j, p, beta, h=1e-30):
    """dW/dlambda_j by complex step: exact to machine precision, no subtraction."""
    z = np.array(lam, dtype=complex)
    z[j] += 1j * h
    return energy(z, p, beta).imag / h


def traction(l2, l1, p, beta):
    l3 = 1. / (l1 * l2)
    lam = (l1, l2, l3)
    return l2 * dW(lam, 1, p, beta) - l3 * dW(lam, 2, p, beta)


def solve_l2(l1, p, beta, guess):
    """Root of the traction-free condition nearest the previous point of the path."""
    f = lambda x: traction(x, l1, p, beta)
    for s in (1.002, 1.01, 1.05, 1.2, 1.5, 2.0):
        a, b = guess / s, guess * s
        if f(a) * f(b) < 0:
            return brentq(f, a, b, xtol=1e-15, rtol=1e-15, maxiter=200)
    raise RuntimeError(f"no bracket at l1={l1}")


class Path:
    """lambda_2(lambda_1) by continuation, cached so bisection reuses nearby guesses."""

    def __init__(self, p, beta):
        self.p, self.beta = p, beta
        self.last = (1.0, 1.0)

    def l2(self, l1):
        l1p, l2p = self.last
        guess = l2p * (l1 / l1p) ** -0.5
        x = solve_l2(l1, self.p, self.beta, guess)
        self.last = (l1, x)
        return x

    def slopes(self, l1, h=1e-5):
        a, b = self.l2(l1 - h), self.l2(l1 + h)
        d2 = (b - a) / (2 * h)
        d3 = (1. / ((l1 + h) * b) - 1. / ((l1 - h) * a)) / (2 * h)
        return d2, d3


def fd_l1cr(p, beta, l1max, step=2e-3):
    path = Path(p, beta)
    bad = lambda x: max(path.slopes(x)) >= 0.
    x0 = 1.0 + 2e-5
    if bad(x0):
        return 1.0
    xs = np.arange(x0, l1max + 1e-12, step)
    prev = xs[0]
    for x in xs[1:]:
        if bad(x):
            a, b = prev, x
            while b - a > 1e-7:
                m = 0.5 * (a + b)
                a, b = (a, m) if bad(m) else (m, b)
            return b
        prev = x
    return None


def criterion_l1cr(p, beta, l1max, ngrid=2000):
    """lambda_1cr from the algebraic criterion at full precision, as in plot-cases.py
    (the cr-*-lcr keys are rounded to three decimals, too coarse for the comparison)."""
    import importlib.util as iu
    s = iu.spec_from_file_location("hr", os.path.join(os.path.dirname(_HERE),
                                                      "hyperbolic-reduction.py"))
    hr = iu.module_from_spec(s)
    s.loader.exec_module(hr)
    t = beta - np.radians(p['phi'])
    U = p['A'] + p['B'] * np.cos(t) ** 2
    V = p['A'] + p['B'] * np.sin(t) ** 2
    W = p['A'] + p['C']
    g, k = np.full(NFAM, p['k1'] / p['mu']), np.full(NFAM, p['k2'])
    f = lambda x: min(hr.N2_N3(x, U, V, W, g, k)[:2])
    if f(1.0 + 1e-9) <= 0:
        return 1.0
    xs = np.linspace(1.0 + 1e-9, l1max, ngrid)
    prev = xs[0]
    for x in xs[1:]:
        if f(x) <= 0:
            a, b = prev, x
            while b - a > 1e-9:
                m = 0.5 * (a + b)
                a, b = (a, m) if f(m) <= 0 else (m, b)
            return b
        prev = x
    return None


if __name__ == "__main__":
    T, diffs, nboth, nagree = {}, [], 0, 0
    print(f"{'set':18s} {'dir':3s} {'FD':>10s} {'criterion':>10s} {'diff':>9s}")
    for key, (rep, rec, l1max) in SETS.items():
        for tag, p in (('rep', rep), ('rec', rec)):
            for d, beta in (('z', 0.), ('th', np.pi / 2)):
                c = fd_l1cr(p, beta, l1max)
                ref = criterion_l1cr(p, beta, l1max)
                T[f"fd-{key}-{tag}-{d}-lcr"] = tv.fmt(c, 3) if c else "none"
                nboth += 1
                if c is None and ref is None:
                    nagree += 1
                    diff = ""
                elif c is not None and ref is not None:
                    diffs.append(abs(c - ref))
                    nagree += abs(c - ref) < 5e-4
                    diff = f"{c - ref:+.1e}"
                else:
                    diff = "MISMATCH"
                cs = f"{c:.6f}" if c else "none"
                rs = f"{ref:.6f}" if ref else "none"
                print(f"{key + ' ' + tag:18s} {d:3s} {cs:>10s} {rs:>10s} {diff:>9s}")
    T["fd-ncompared-word"] = tv.word(nboth)
    T["fd-nagree-word"] = tv.word(nagree)
    m = max(diffs) if diffs else 0.
    e = int(np.floor(np.log10(m))) if m > 0 else 0
    T["fd-maxdiff"] = f"{m / 10 ** e:.0f}\\times10^{{{e}}}" if m > 0 else "0"
    tv.emit("fd-check", T)
