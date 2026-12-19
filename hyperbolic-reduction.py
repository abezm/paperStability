"""
Reduction of the transverse-stretch problem in uniaxial TENSION.

General model: N fiber families, arbitrary orientations, and a SEPARATE
gamma_i, k_i per family.

    W    = (I1-3)/2 + sum_i (gamma_i / 2 k_i) [exp(k_i E_i^2) - 1]
    E_i  = U_i(l1^2-1) + V_i(l2^2-1) + W(l3^2-1)
    U_i  = A + B cos^2 t_i ,  V_i = A + B sin^2 t_i ,  W = A + C   <-- W is COMMON

KEY STRUCTURE.  Differentiating the energy, the traction-free condition is

    F  =  P * l2^2  -  Q * l3^2  =  0 ,
    P  =  1 + 2 sum_i V_i Sh_i ,   Q = 1 + 2 W sum_i Sh_i ,
    Sh_i = gamma_i E_i exp(k_i E_i^2)

F is LINEAR in l2^2 and l3^2; all the exponential nonlinearity sits in P and Q,
which depend on the fiber invariants E_i alone.  Two facts make this work, and
neither is disturbed by giving each family its own gamma_i, k_i:

  (a) W = A + C multiplies J4 = l3^2, the out-of-plane invariant, so it is
      COMMON to every family - no fiber orientation can change it.
  (b) E_i is purely kinematic/structural: it contains no gamma and no k.
      Per-family material constants only re-shape the scalar Sh_i(E_i).

With incompressibility l2^2 l3^2 = 1/l1^2 this inverts exactly:

    l2 = l1^(-1/2) (Q/P)^(1/4) ,     l3 = l1^(-1/2) (P/Q)^(1/4)          (EXACT)

so l2, l3 are never iterated on.  (In hyperbolic-polar variables,
e^{2phi} = l1 l2^2 = sqrt(Q/P); the hyperbolic picture is the geometric reading
of the same fact.)

WHAT REMAINS.  Self-consistency in the E_i: N scalar equations, l2 eliminated.

COAXIAL LOADING (beta = 0 or pi/2 - the experimental protocol).  All families
share U, V, so all E_i collapse to a single E *even when gamma_i, k_i differ*.
Sh(E) = sum_i gamma_i E exp(k_i E^2) is then a scalar mixture, and
back-substitution gives a DEPRESSED CUBIC whose coefficients depend on E only:

    U l1^3 - (E + X) l1 + Psi(E) = 0 ,   X = U + V + W,          (Cardano)
    Psi(E) = [ (V+W) + 4 V W Sh ] / sqrt(PQ) .

Sweep E -> l1 and l2 in closed form, no iteration.  Under the HGO specialisation
(A = C = 0) this cubic reduces EXACTLY to Peyraut's u^3 - u^2 + eta = 0 with
u = sin^2(theta): his result is the special case A = C = 0, n = 1.

EXISTENCE AND UNIQUENESS.  Psi'(Sh) = -(V-W)^2 / (P^3 r^3) <= 0, and
Sh'(E) = sum_i gamma_i (1 + 2 k_i E^2) exp(k_i E^2) > 0 - a sum of positive
terms, so it stays strictly increasing for ANY gamma_i, k_i > 0.  Hence
Phi(E) = E - U l1^2 + X - Psi(E)/l1 is strictly increasing: at most one root.
Phi -> -inf as P -> 0+ and Phi -> +inf as E -> inf, so exactly one root exists.
=> existence + uniqueness of l2 for every l1.

AUXETIC (NON-)CRITERION.  With Lam = sqrt(PQ) and
T_i = 2 gamma_i (1 + 2 k_i E_i^2) exp(k_i E_i^2) = 2 dSh_i/dE_i > 0 always,

    N2 = l3^2 Q + sum_i T_i (U_i l1^2 - W l3^2)(V_i l2^2 - W l3^2)
    N3 = l2^2 P + sum_i T_i (V_i l2^2 - U_i l1^2)(V_i l2^2 - W l3^2)

(verified symbolically against main.tex's operator form Eqs. N2-hyp / N3-hyp, up
to the overall factor 2 already flagged in stab_test_2026.py - it cancels in the
sign test).  Non-auxetic response is N2 > 0 and N3 > 0, and
dl_k/dl1 = -(l_k/l1) N_k/(N2+N3).

On the equilibrium path l2^2 P = l3^2 Q = Lam/l1, so both N's share that term.
For ONE family (or coaxial symmetric families) the coupling term collapses to

    V l2^2 - W l3^2 = (V - W) / (l1 sqrt(PQ))       <-- vanishes iff V = W

which makes the criterion linear in U l1^2 and gives the corollary: if V = W the
material is NEVER auxetic (N2 = N3 = Lam/l1 > 0).

ADMISSIBILITY.  Needs P, Q > 0 (the tension branch) and W = A + C >= 0.

Validated in _selftest(): l2 matches a direct fsolve on F to ~1e-16 and the
analytic dl2/dl1 matches a finite difference of the exact path to ~1e-10, for
N = 1..4 families with distinct gamma_i, k_i; the criterion reproduces every
critical l1 reported in main.tex.
"""

import numpy as np
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# Number of fibre families.  Two is the standard symmetric pair of arterial
# modelling, but nothing here depends on it: every routine below infers n from
# the length of the (gamma, k) arrays.  Under COAXIAL loading the n families
# share U, V and W, hence the same fibre strain E, so n enters only as a
# multiplicative factor: n families with gamma == 1 family with n*gamma
# (verified in verify-paper.py).
# ---------------------------------------------------------------------------
NFAM = 2


# ----------------------------------------------------------------------
# per-family constitutive scalars (gam, k are ARRAYS, one entry per family)
# ----------------------------------------------------------------------
def Sh_i(E, gam, k):
    """Sh_i = gamma_i E_i exp(k_i E_i^2)  (elementwise)."""
    return gam * E * np.exp(k * E**2)


def T_i(E, gam, k):
    """T_i = 2 dSh_i/dE_i = 2 gamma_i (1 + 2 k_i E_i^2) exp(k_i E_i^2) > 0."""
    return 2.0 * gam * (1.0 + 2.0 * k * E**2) * np.exp(k * E**2)


def PQ(E, V, W, gam, k):
    S = Sh_i(E, gam, k)
    return 1.0 + 2.0 * np.sum(V * S), 1.0 + 2.0 * W * np.sum(S)


def stretches(E, l1, V, W, gam, k):
    """l2, l3 in CLOSED FORM given the fiber invariants E (any N, any gam_i, k_i)."""
    P, Q = PQ(E, V, W, gam, k)
    l2 = np.sqrt(np.sqrt(Q / P) / l1)
    return l2, 1.0 / (l1 * l2)


# ----------------------------------------------------------------------
# general N families: N scalar equations in the E_i (l2 already eliminated)
# ----------------------------------------------------------------------
def residual_E(E, l1, U, V, W, gam, k):
    l2, l3 = stretches(E, l1, V, W, gam, k)
    return E - (U * (l1**2 - 1) + V * (l2**2 - 1) + W * (l3**2 - 1))


# ----------------------------------------------------------------------
# coaxial loading (beta = 0 or pi/2): U, V, W scalars; E_i all collapse to one E
# ----------------------------------------------------------------------
def Sh_mix(E, gam, k):
    """Sh(E) = sum_i gamma_i E exp(k_i E^2) -- the per-family mixture."""
    return float(np.sum(gam * E * np.exp(k * E**2)))


def _PQ_coax(E, V, W, gam, k):
    S = Sh_mix(E, gam, k)
    return 1.0 + 2.0 * V * S, 1.0 + 2.0 * W * S, S


def E_floor(V, W, gam, k):
    """Smallest E with P > 0 and Q > 0 (the tension branch)."""
    lo = -np.inf
    for c in (V, W):
        if c <= 0.0:
            continue
        f = lambda E: 1.0 + 2.0 * c * Sh_mix(E, gam, k)
        a = -1e-6
        while f(a) > 0 and a > -50.0:
            a *= 2.0
        if f(a) > 0:
            continue
        lo = max(lo, brentq(f, a, -1e-14, xtol=1e-15))
    return lo


def solve_l2(l1, U, V, W, gam, k):
    """l2 given l1: monotone 1-D root find in E (unique root guaranteed)."""
    gam, k = np.atleast_1d(gam), np.atleast_1d(k)
    # X = U + V + W = tr(H) = 1 for any legitimate GST model (HGO, GHO, HNO):
    # the paper writes 1 directly.  It is kept general here so the routine also
    # works for a structure tensor that is not trace-normalised.
    X = U + V + W

    def Psi(E):
        P, Q, _ = _PQ_coax(E, V, W, gam, k)
        r = np.sqrt(Q / P)
        return V * r + (W / r if W > 0 else 0.0)   # W = 0 (HGO): term vanishes

    Ef = E_floor(V, W, gam, k)
    kmax = float(np.max(k))
    a = (Ef + 1e-12) if np.isfinite(Ef) else -np.sqrt(650.0 / kmax)
    b = min(max(1.0, U * l1**2) + 5.0, np.sqrt(650.0 / kmax))
    E = brentq(lambda E: E - U * l1**2 + X - Psi(E) / l1, a, b, xtol=1e-15, rtol=8.9e-16)

    P, Q, _ = _PQ_coax(E, V, W, gam, k)
    l2 = np.sqrt(np.sqrt(Q / P) / l1)
    return l2, 1.0 / (l1 * l2), E


def solve_l2_vec(l1, U, V, W, gam, k):
    """solve_l2 for an ARRAY of l1 at once: the same monotone equation in E, the same
    bracket, solved by bisection run on every point together down to machine precision.
    E_floor does not depend on l1 and is computed once.  Returns arrays (l2, l3, E);
    raises ValueError where solve_l2 would fail (a bracket without a sign change)."""
    l1 = np.asarray(l1, float)
    gam, k = np.atleast_1d(gam), np.atleast_1d(k)
    X = U + V + W

    def f(E):
        S = E * np.sum(gam * np.exp(k * E[:, None] ** 2), axis=1)
        r = np.sqrt((1.0 + 2.0 * W * S) / (1.0 + 2.0 * V * S))
        Psi = V * r + (W / r if W > 0 else 0.0)
        return E - U * l1**2 + X - Psi / l1

    Ef = E_floor(V, W, gam, k)
    kmax = float(np.max(k))
    a = np.full(l1.shape, (Ef + 1e-12) if np.isfinite(Ef) else -np.sqrt(650.0 / kmax))
    b = np.minimum(np.maximum(1.0, U * l1**2) + 5.0, np.sqrt(650.0 / kmax))
    fa, fb = f(a), f(b)
    if not (np.all(np.isfinite(fa)) and np.all(np.isfinite(fb)) and np.all(fa * fb <= 0)):
        raise ValueError("no sign change in the bracket")
    for _ in range(80):                     # 80 halvings shrink any bracket below 1 ulp
        m = 0.5 * (a + b)
        fm = f(m)
        left = np.sign(fm) == np.sign(fa)
        a, fa = np.where(left, m, a), np.where(left, fm, fa)
        b = np.where(left, b, m)
        if np.all(b - a <= 4e-16 * np.maximum(1.0, np.abs(a))):
            break
    E = 0.5 * (a + b)
    S = E * np.sum(gam * np.exp(k * E[:, None] ** 2), axis=1)
    l2 = np.sqrt(np.sqrt((1.0 + 2.0 * W * S) / (1.0 + 2.0 * V * S)) / l1)
    return l2, 1.0 / (l1 * l2), E


def path_from_E(E, U, V, W, gam, k, l1_min=1.0):
    """Whole equilibrium path with NO iteration: depressed cubic in l1 (Cardano)."""
    gam, k = np.atleast_1d(gam), np.atleast_1d(k)
    X = U + V + W
    P, Q, S = _PQ_coax(E, V, W, gam, k)
    Psi = ((V + W) + 4.0 * V * W * S) / np.sqrt(P * Q)

    roots = np.roots([U, 0.0, -(E + X), Psi])
    real = roots[np.abs(roots.imag) < 1e-9].real
    cand = real[real >= l1_min]
    if cand.size == 0:
        return None
    l1 = cand.min()
    l2 = np.sqrt(np.sqrt(Q / P) / l1)
    return l1, l2, 1.0 / (l1 * l2)


# ----------------------------------------------------------------------
# auxetic criterion (works for any N, any gam_i, k_i)
# ----------------------------------------------------------------------
def N2_N3(l1, U, V, W, gam, k):
    """Non-auxetic <=> N2 > 0 and N3 > 0.  dl_k/dl1 = -(l_k/l1) N_k/(N2+N3)."""
    gam, k = np.atleast_1d(gam), np.atleast_1d(k)
    U, V = np.atleast_1d(U), np.atleast_1d(V)
    if U.size == 1 and gam.size > 1:               # coaxial: replicate structure
        U, V = np.full(gam.shape, U[0]), np.full(gam.shape, V[0])

    l2, l3, E = solve_l2(l1, float(U[0]), float(V[0]), W, gam, k)
    Ev = np.full(gam.shape, E)
    P, Q = PQ(Ev, V, W, gam, k)
    T = T_i(Ev, gam, k)
    Pt = V * l2**2 - W * l3**2
    Qt = U * l1**2 - W * l3**2
    Rt = V * l2**2 - U * l1**2
    N2 = l3**2 * Q + np.sum(T * Qt * Pt)
    N3 = l2**2 * P + np.sum(T * Rt * Pt)
    return N2, N3, l2, l3


def critical_l1(U, V, W, gam, k, l1_max=1.8):
    """Smallest l1 at which non-auxetic response is lost (None if stable)."""
    if abs(V - W) < 1e-14 and np.atleast_1d(gam).size == 1:
        return None                                # V = W  =>  never auxetic
    g = np.linspace(1.001, l1_max, 250)
    v = [min(N2_N3(x, U, V, W, gam, k)[:2]) for x in g]
    # A set can already be auxetic at the origin.  At l1 = 1 we have E = 0, S = 0,
    # P = Q = 1 and T_i = 2 gamma_i, so for W = 0
    #     N3(1) = 1 + sum_i 2 gamma_i V (V - U),
    # which is negative whenever the fibres are stiff enough AND lie closer to the
    # loading axis than to the transverse one (U > V).  Scanning only for a sign
    # CHANGE misses that case and reports such a set as non-auxetic.
    if v[0] <= 0.:
        return 1.0
    for i in range(len(g) - 1):
        if v[i] > 0 >= v[i + 1]:
            return brentq(lambda x: min(N2_N3(x, U, V, W, gam, k)[:2]),
                          g[i], g[i + 1], xtol=1e-10)
    return None


def structure(kop, kip, theta_deg, longitudinal):
    """(U, V, W) for coaxial loading, from the dispersion parameters."""
    A = 2.0 * kop * kip
    B = 2.0 * kop * (1.0 - 2.0 * kip)
    C = 1.0 - 3.0 * A - B
    beta = 0.0 if longitudinal else np.pi / 2
    t = beta - np.radians(theta_deg)
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C


# ----------------------------------------------------------------------
def _selftest():
    from scipy.optimize import fsolve

    def F_direct(l2, l1, U, V, W, gam, k):
        l3 = 1.0 / (l1 * l2)
        E = U * (l1**2 - 1) + V * (l2**2 - 1) + W * (l3**2 - 1)
        S = Sh_i(E, gam, k)
        return l2**2 * (1 + 2 * np.sum(V * S)) - l3**2 * (1 + 2 * W * np.sum(S))

    rng = np.random.default_rng(3)
    print("--- N families, DISTINCT gamma_i / k_i: l2 and dl2/dl1 vs ground truth ---")
    A, B = 0.18, 0.34
    C = 1 - 3 * A - B
    for label, ts in [("N=2 coaxial", [-41.0, 41.0]), ("N=2 skew   ", [-11.0, 71.0]),
                      ("N=3        ", [12.0, 47.0, 76.0]),
                      ("N=4        ", [5.0, 33.0, 58.0, 84.0])]:
        t = np.radians(np.array(ts))
        N = t.size
        U, V, W = A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C
        gam = rng.uniform(0.5, 20.0, N)
        k = rng.uniform(0.5, 12.0, N)
        e2, ed = [], []
        for l1 in np.linspace(1.02, 1.8, 50):
            E = fsolve(residual_E, np.full(N, 1e-3), args=(l1, U, V, W, gam, k), xtol=1e-13)
            l2, l3 = stretches(E, l1, V, W, gam, k)
            ref = fsolve(F_direct, 1 / np.sqrt(l1), args=(l1, U, V, W, gam, k), xtol=1e-13)[0]
            e2.append(abs(l2 - ref) / ref)

            P, Q = PQ(E, V, W, gam, k)
            T = T_i(E, gam, k)
            Pt = V * l2**2 - W * l3**2
            N2 = l3**2 * Q + np.sum(T * (U * l1**2 - W * l3**2) * Pt)
            N3 = l2**2 * P + np.sum(T * (V * l2**2 - U * l1**2) * Pt)
            h = 1e-6
            lp = fsolve(F_direct, ref, args=(l1 + h, U, V, W, gam, k), xtol=1e-14)[0]
            lm = fsolve(F_direct, ref, args=(l1 - h, U, V, W, gam, k), xtol=1e-14)[0]
            ed.append(abs(-(l2 / l1) * N2 / (N2 + N3) - (lp - lm) / (2 * h)))
        print(f"  {label}  max rel.err(l2) = {max(e2):.1e}   max err(dl2/dl1) = {max(ed):.1e}")

    print("--- coaxial cubic (Cardano, no iteration), distinct gamma_i / k_i ---")
    U, V, W = A + B * np.cos(np.radians(41.0))**2, A + B * np.sin(np.radians(41.0))**2, A + C
    gam, k = np.array([2.17, 5.12]), np.array([9.71, 7.19])
    err = []
    for E in np.linspace(1e-6, 2.0, 300):
        out = path_from_E(E, U, V, W, gam, k)
        if out is None or out[0] > 1.8:
            continue
        l1, l2, _ = out
        ref = fsolve(F_direct, 1 / np.sqrt(l1),
                     args=(l1, np.full(NFAM, U), np.full(NFAM, V), W, gam, k), xtol=1e-13)[0]
        err.append(abs(l2 - ref) / ref)
    print(f"  gamma = {gam}, k = {k}   max rel.err(l2) = {max(err):.1e}")

    print("--- critical l1 vs the values reported in main.tex (single gamma, k) ---")
    unstable = {
        "garcia12-A": ((0.5, 0.0, 3.011, 21.972, 0.7667, 63.67), (None, 1.56)),
        "garcia12-B": ((0.5, 0.0, 14.085, 37.202, 3.4752, 43.88), (1.41, 1.45)),
        "garcia12-C": ((0.5, 0.0, 45.055, 24.655, 5.3279, 42.19), (1.13, 1.23)),
        "holz15":     ((0.493, 0.116, 5.89, 10.07, 21.62, 42.01), (1.21, 1.29)),
    }
    for name, ((kop, kip, k1, mu, k2, th), rep) in unstable.items():
        for j, lg in enumerate((True, False)):
            Us, Vs, Ws = structure(kop, kip, th, lg)
            g2 = np.full(NFAM, k1 / mu)               # NFAM equivalent families
            k2v = np.full(NFAM, k2)
            c = critical_l1(Us, Vs, Ws, g2, k2v)
            got = f"{c:.4f}" if c else "stable"
            exp = f"{rep[j]:.2f}" if rep[j] else "-"
            print(f"  {name:11s} {'long' if lg else 'circ'}  l1_crit = {got:>8s}   main.tex: {exp:>6s}")


if __name__ == "__main__":
    _selftest()
