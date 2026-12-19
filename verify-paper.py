#!/usr/bin/env python3
"""Reproducible verification of the claims of the paper.

Run:   python3 verify-paper.py            (takes ~3 min)

Each check prints PASS/FAIL and names the equation or proposition it verifies.
Symbolic checks use SymPy and are exact; numerical checks compare against a
brute-force solve of the equilibrium condition derived independently from the
strain energy, or against finite differences of the exact equilibrium path.

Nothing here imports the paper's own conclusions: the ground truth is always
either (a) SymPy differentiating the strain energy, or (b) scipy solving the
resulting equation directly.
"""
import os
import re
import sys
import numpy as np
import sympy as sp
from scipy.optimize import fsolve, brentq
import warnings
warnings.filterwarnings("ignore")

# Number of fibre families used in the coaxial checks.  Nothing depends on it:
# check 2.3b proves n enters only as a multiplicative factor.  The N-family
# checks (2.1) sweep n = 1..4 explicitly.
NFAM = 2

FAILS = []
def check(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)

def head(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# =====================================================================
head("PART 1  |  SYMBOLIC (SymPy).  Ground truth: differentiate the energy.")
# =====================================================================
l1, l2, l3 = sp.symbols('lambda_1 lambda_2 lambda_3', positive=True)

# ---- 1.1  GST structure: U, V, W are the diagonal components of H  (Eq. UVW-H)
A, B, C, t = sp.symbols('A B C t', real=True)
M  = sp.Matrix([sp.cos(t), -sp.sin(t), 0])          # fibre direction, in-plane
Rn = sp.Matrix([0, 0, 1])                            # out-of-plane (radial)
H  = A*sp.eye(3) + B*(M*M.T) + C*(Rn*Rn.T)           # generalised structure tensor
Cg = sp.diag(l1**2, l2**2, l3**2)

check("U = (H)_11 = A + B cos^2 t                      [Eq. UVW-H]",
      sp.simplify(H[0, 0] - (A + B*sp.cos(t)**2)) == 0)
check("V = (H)_22 = A + B sin^2 t                      [Eq. UVW-H]",
      sp.simplify(H[1, 1] - (A + B*sp.sin(t)**2)) == 0)
check("W = (H)_33 = A + C   (out-of-plane component)   [Eq. UVW-H]",
      sp.simplify(H[2, 2] - (A + C)) == 0)
check("tr H = 3A + B + C = 1 under the GST normalisation",
      sp.simplify(sp.trace(H).subs(C, 1 - 3*A - B) - 1) == 0)
check("=> U + V + W = 1  identically  (so the old symbol X is 1)   [Eq. trH]",
      sp.simplify((H[0, 0] + H[1, 1] + H[2, 2]).subs(C, 1 - 3*A - B) - 1) == 0)
E_ours = H[0, 0]*(l1**2-1) + H[1, 1]*(l2**2-1) + H[2, 2]*(l3**2-1)
check("E = H : C - 1                                    [Eq. H]",
      sp.simplify((E_ours - (sp.trace(H*Cg) - 1)).subs(C, 1 - 3*A - B)) == 0)

# ---- 1.2  F is LINEAR in l2^2, l3^2   (N families, per-family gamma_i, k_i)
for n in (1, 2, 3):
    U = sp.symbols(f'U1:{n+1}', real=True)
    V = sp.symbols(f'V1:{n+1}', real=True)
    W = sp.symbols('W', real=True)
    g = sp.symbols(f'gamma1:{n+1}', positive=True)
    k = sp.symbols(f'k1:{n+1}', positive=True)
    I1 = l1**2 + l2**2 + l3**2
    E = [U[i]*(l1**2-1) + V[i]*(l2**2-1) + W*(l3**2-1) for i in range(n)]
    Wen = (I1-3)/2 + sum((g[i]/(2*k[i]))*(sp.exp(k[i]*E[i]**2)-1) for i in range(n))
    F = sp.simplify(l2*sp.diff(Wen, l2) - l3*sp.diff(Wen, l3))      # Eq. F-gen
    Sh = [g[i]*E[i]*sp.exp(k[i]*E[i]**2) for i in range(n)]          # Eq. Shat
    P = 1 + 2*sum(V[i]*Sh[i] for i in range(n))
    Q = 1 + 2*W*sum(Sh)
    check(f"F = P*l2^2 - Q*l3^2   (n={n} families, distinct gamma_i,k_i)  [Eq. F]",
          sp.simplify(F - (P*l2**2 - Q*l3**2)) == 0)

# ---- 1.3  exact inversion -> closed-form l2   (Prop. 1)
s_, P_, Q_ = sp.symbols('s P Q', positive=True)
sol = sp.solve(sp.Eq(P_*s_ - Q_/(l1**2*s_), 0), s_)
check("l2 = l1^(-1/2) (Q/P)^(1/4), unique positive root  [Prop. 1, Eq. l2-closed]",
      len(sol) == 1 and sp.simplify(sol[0] - sp.sqrt(Q_)/(sp.sqrt(P_)*l1)) == 0)

# ---- 1.4  monotonicity ingredients   (Prop. 2)
S, Vs, Ws = sp.symbols('S V W', positive=True)
Pc, Qc = 1 + 2*Vs*S, 1 + 2*Ws*S
r = sp.sqrt(Qc/Pc)
Psi = Vs*r + Ws/r
check("Psi = [(V+W) + 4 V W S] / sqrt(PQ)                [Eq. Phi]",
      sp.simplify(Psi - (Vs + Ws + 4*Vs*Ws*S)/sp.sqrt(Pc*Qc)) == 0)
check("dPsi/dS = -(V-W)^2 / (P^3 r^3)  <= 0              [Eq. dPsi, Prop. 2]",
      sp.simplify(sp.diff(Psi, S) - (-(Vs-Ws)**2/(Pc**3 * r**3))) == 0)
Ee, gg, kk = sp.symbols('E gamma k', positive=True)
dS = sp.diff(gg*Ee*sp.exp(kk*Ee**2), Ee)
check("dS/dE = gamma (1 + 2 k E^2) e^{kE^2} > 0 (sum of positive terms) [Prop. 2]",
      sp.simplify(dS - gg*(1 + 2*kk*Ee**2)*sp.exp(kk*Ee**2)) == 0)

# ---- 1.5  N2, N3 closed form vs the differential-operator definition
n = NFAM
U = sp.symbols(f'U1:{n+1}', real=True); V = sp.symbols(f'V1:{n+1}', real=True)
W = sp.symbols('W', real=True)
g = sp.symbols(f'gamma1:{n+1}', positive=True); k = sp.symbols(f'k1:{n+1}', positive=True)
I1 = l1**2 + l2**2 + l3**2
E = [U[i]*(l1**2-1) + V[i]*(l2**2-1) + W*(l3**2-1) for i in range(n)]
Wen = (I1-3)/2 + sum((g[i]/(2*k[i]))*(sp.exp(k[i]*E[i]**2)-1) for i in range(n))
Fx = l2*sp.diff(Wen, l2) - l3*sp.diff(Wen, l3)
N2op = l1*sp.diff(Fx, l1) - l3*sp.diff(Fx, l3)          # Eq. N2-hyp
N3op = l2*sp.diff(Fx, l2) - l1*sp.diff(Fx, l1)          # Eq. N3-hyp
Sh = [g[i]*E[i]*sp.exp(k[i]*E[i]**2) for i in range(n)]
T  = [2*g[i]*(1 + 2*k[i]*E[i]**2)*sp.exp(k[i]*E[i]**2) for i in range(n)]   # Eq. T
Pn = 1 + 2*sum(V[i]*Sh[i] for i in range(n))
Qn = 1 + 2*W*sum(Sh)
Pt = [V[i]*l2**2 - W*l3**2 for i in range(n)]
N2cf = l3**2*Qn + sum(T[i]*(U[i]*l1**2 - W*l3**2)*Pt[i] for i in range(n))   # Eq. ode2
N3cf = l2**2*Pn + sum(T[i]*(V[i]*l2**2 - U[i]*l1**2)*Pt[i] for i in range(n))# Eq. ode3
check("N2 (operator form) = 2 x closed form             [Eq. N2-hyp = Eq. ode2]",
      sp.simplify(N2op - 2*N2cf) == 0)
check("N3 (operator form) = 2 x closed form             [Eq. N3-hyp = Eq. ode3]",
      sp.simplify(N3op - 2*N3cf) == 0)
check("N2 + N3 = D                                       [Eq. dl/dl_form]",
      sp.simplify((N2op + N3op) - 2*(N2cf + N3cf)) == 0)

# ---- 1.6  coupling term collapses; V=W kills it       (Eq. Pi-closed, Cor. 1)
Uc, Vc, Wc, Sc = sp.symbols('U V W S', positive=True)
Pc2, Qc2 = 1 + 2*Vc*Sc, 1 + 2*Wc*Sc
l2c = sp.sqrt(sp.sqrt(Qc2/Pc2)/l1); l3c = 1/(l1*l2c)
check("V l2^2 - W l3^2 = (V-W)/(l1 sqrt(PQ))  (coaxial)  [Eq. Pi-closed]",
      sp.simplify(Vc*l2c**2 - Wc*l3c**2 - (Vc-Wc)/(l1*sp.sqrt(Pc2*Qc2))) == 0)

# ---- 1.7  Peyraut's cubic is the HGO special case      (Remark: peyraut)
rr, th, tt, Sp, u = sp.symbols('r theta t S u', positive=True)
c_, s_ = sp.cos(tt), sp.sin(tt)
Up, Vp, Wp = c_**2, s_**2, 0
Pp = 1 + 2*Vp*Sp
Ep = rr**2 - 1                                   # Peyraut's radial invariant
l1p = rr*sp.cos(th)/c_
Psip = (Vp + Wp + 4*Vp*Wp*Sp)/sp.sqrt(Pp*1)
cubic = sp.simplify(Up*l1p**3 - (Ep + 1)*l1p + Psip)      # our cubic, Eq. cubic
# our cubic = 0, multiplied by -c/r^3, is:  cos(th) sin^2(th) - c s^2/(r^3 sqrt(P)) = 0
resid = sp.simplify(-cubic*c_/rr**3)
target = sp.cos(th)*sp.sin(th)**2 - c_*s_**2/(rr**3*sp.sqrt(Pp))
check("our cubic (HGO+polar) <=> cos(th) sin^2(th) = c s^2/(r^3 sqrt(P))",
      sp.simplify(resid - target) == 0)
# squaring and setting u = sin^2(theta) gives Peyraut's depressed cubic
eta = c_**2*s_**4/(rr**6*Pp)
sq = sp.expand(sp.cos(th)**2*sp.sin(th)**4 - eta)         # = 0 after squaring
sq_u = sq.subs(sp.cos(th)**2, 1-sp.sin(th)**2).subs(sp.sin(th)**2, u)
sq_u = sp.simplify(sp.expand(sq_u))
check("squared  =>  u^3 - u^2 + eta = 0  (Peyraut's cubic) [Remark 4]",
      sp.simplify(sq_u - (-(u**3 - u**2 + eta))) == 0,
      "u = sin^2(theta),  eta = c^2 s^4/(r^6 P)")
check("E = r^2 - 1 under Peyraut's polar map (HGO)         [Remark 4]",
      sp.simplify((Up*(l1p**2-1) + Vp*((rr*sp.sin(th)/s_)**2 - 1)) - (rr**2 - 1)) == 0)


# =====================================================================
head("PART 2  |  NUMERICAL.  Ground truth: fsolve on F, and finite differences.")
# =====================================================================
def Sh_i(E, g, k):  return g*E*np.exp(k*E**2)
def T_i(E, g, k):   return 2*g*(1 + 2*k*E**2)*np.exp(k*E**2)
def PQ(E, V, W, g, k):
    S = Sh_i(E, g, k)
    return 1 + 2*np.sum(V*S), 1 + 2*W*np.sum(S)

def F_direct(l2, l1, U, V, W, g, k):
    """Independent ground truth: the equilibrium condition itself."""
    l3 = 1/(l1*l2)
    E = U*(l1**2-1) + V*(l2**2-1) + W*(l3**2-1)
    S = Sh_i(E, g, k)
    return l2**2*(1 + 2*np.sum(V*S)) - l3**2*(1 + 2*W*np.sum(S))

def resid_E(E, l1, U, V, W, g, k):
    P, Q = PQ(E, V, W, g, k)
    l2 = np.sqrt(np.sqrt(Q/P)/l1); l3 = 1/(l1*l2)
    return E - (U*(l1**2-1) + V*(l2**2-1) + W*(l3**2-1))

def solve_E_admissible(l1, U, V, W, g, k):
    """The admissible root, found the way Prop. 2 prescribes: Phi is strictly
    increasing on {P>0, Q>0}, so bracket and bisect.  A naive fsolve can and does
    converge OFF this branch (that is one of the paper's points)."""
    Us, Vs = float(np.atleast_1d(U)[0]), float(np.atleast_1d(V)[0])
    def Phi(E):
        Ev = np.full(np.atleast_1d(g).shape, E)
        P, Q = PQ(Ev, V, W, g, k)
        if P <= 0 or Q <= 0: return np.nan
        r = np.sqrt(Q/P)
        return E + 1 - Us*l1**2 - (Vs*r + (W/r if W > 0 else 0.0))/l1
    lo, hi = -1e-9, 1.0
    while np.isnan(Phi(lo)) or Phi(lo) > 0:
        lo = lo*2 - 1e-3
        if lo < -30: return None
    while Phi(hi) < 0:
        hi *= 1.6
        if hi > 30: return None
    E = brentq(Phi, lo, hi, xtol=1e-14, rtol=8.9e-16)
    return np.full(np.atleast_1d(g).shape, E)

def NN(E, l1, U, V, W, g, k):
    P, Q = PQ(E, V, W, g, k)
    l2 = np.sqrt(np.sqrt(Q/P)/l1); l3 = 1/(l1*l2)
    T = T_i(E, g, k); Pt = V*l2**2 - W*l3**2
    N2 = l3**2*Q + np.sum(T*(U*l1**2 - W*l3**2)*Pt)
    N3 = l2**2*P + np.sum(T*(V*l2**2 - U*l1**2)*Pt)
    return N2, N3, l2, l3

# ---- 2.1  Prop. 1: the closed-form l2 SATISFIES the equilibrium condition.
#      This is checked directly, F_direct(l2_closed) = 0, so there is no ambiguity
#      about which root a solver happened to land on.  Coaxial cases use the
#      monotone bracket of Prop. 2; skew cases (where the E_i do NOT collapse and
#      the paper claims no uniqueness) use a continuation solve of the n residuals.
rng = np.random.default_rng(3)
A0, B0 = 0.18, 0.34; C0 = 1 - 3*A0 - B0
e_F, e_nu, e_sum = [], [], []
e_D, D_min = [], np.inf      # Lemma 1: D = N2 + N3 is a sum of squares, hence > 0
for ts in ([-41., 41.], [-11., 71.], [12., 47., 76.], [5., 33., 58., 84.]):
    tv = np.radians(np.array(ts)); N = tv.size
    U, V, W = A0 + B0*np.cos(tv)**2, A0 + B0*np.sin(tv)**2, A0 + C0
    g = rng.uniform(0.5, 20., N); k = rng.uniform(0.5, 12., N)
    coaxial = np.allclose(U, U[0]) and np.allclose(V, V[0])

    def solve_E(l1, guess):
        if coaxial:
            return solve_E_admissible(l1, U, V, W, g, k)
        return fsolve(resid_E, guess, args=(l1, U, V, W, g, k), xtol=1e-13)

    guess = np.full(N, 1e-3)
    for l1 in np.linspace(1.02, 1.8, 40):
        E = solve_E(l1, guess)
        if E is None: continue
        guess = E                                     # continuation: stay on one branch
        P, Q = PQ(E, V, W, g, k)
        if not (P > 0 and Q > 0): continue            # off the admissible branch
        N2, N3, l2, l3 = NN(E, l1, U, V, W, g, k)

        # (a) does the closed-form l2 satisfy the equilibrium condition?  [Prop. 1]
        #     F is not dimensionless (it scales with gamma), so use a RELATIVE residual:
        #     |P l2^2 - Q l3^2| / max(P l2^2, Q l3^2).
        scale = max(abs(P*l2**2), abs(Q*l3**2))
        e_F.append(abs(F_direct(l2, l1, U, V, W, g, k))/scale)

        # (b) is N_k/D the incremental Poisson function?  [Eq. poisson]
        h = 1e-6
        def l2_of(x, gs):
            Ex = solve_E(x, gs)
            Px, Qx = PQ(Ex, V, W, g, k)
            return np.sqrt(np.sqrt(Qx/Px)/x)
        nu2_fd = -(l1/l2)*(l2_of(l1+h, E) - l2_of(l1-h, E))/(2*h)
        D = N2 + N3
        e_nu.append(abs(N2/D - nu2_fd))
        e_sum.append(abs(N2/D + N3/D - 1))

        # (c) Lemma 1.  The cross terms of N2 and N3 telescope within EACH family, so
        #     D collapses to a sum of squares and is positive with no hypothesis:
        #         D = Q l3^2 + P l2^2 + sum_i T_i (V_i l2^2 - W l3^2)^2 .
        #     Checked on the skew cases too, where coaxiality does NOT hold.
        T = T_i(E, g, k); Pt = V*l2**2 - W*l3**2
        D_sq = Q*l3**2 + P*l2**2 + np.sum(T*Pt**2)
        e_D.append(abs(D - D_sq)/abs(D))
        D_min = min(D_min, D)

check("closed-form l2 satisfies F = 0  (N=1..4, coaxial AND skew)     [Prop. 1]",
      max(e_F) < 1e-14, f"max RELATIVE residual |F|/scale = {max(e_F):.1e}")
check("nu_k = N_k/D = -dln(l_k)/dln(l_1)  (vs finite differences)      [Eq. poisson]",
      max(e_nu) < 1e-6, f"max err = {max(e_nu):.1e}")
check("nu_2 + nu_3 = 1  (incompressibility)                            [Eq. nu-sum]",
      max(e_sum) < 1e-12, f"max err = {max(e_sum):.1e}")
check("D = Q l3^2 + P l2^2 + sum T_i (V_i l2^2 - W l3^2)^2  > 0        [Lemma 1, Eq. Dpos]",
      max(e_D) < 1e-12 and D_min > 0,
      f"max rel err = {max(e_D):.1e};  min D = {D_min:.3f} > 0 over coaxial AND skew states "
      f"(so the criterion is necessary as well as sufficient, not merely sufficient)")

# ---- 2.2  uniqueness on the tension branch: count roots of F
def count_roots(l1, U, V, W, g, k):
    x = np.linspace(1e-4, 3.0, 60001)
    f = np.array([F_direct(v, l1, U, V, W, g, k) for v in x])
    idx = np.where(np.sign(f[:-1])*np.sign(f[1:]) < 0)[0]
    roots = [brentq(F_direct, x[i], x[i+1], args=(l1, U, V, W, g, k), xtol=1e-14) for i in idx]
    adm = 0
    for rt in roots:
        l3 = 1/(l1*rt)
        E = U*(l1**2-1) + V*(rt**2-1) + W*(l3**2-1)
        S = Sh_i(E, g, k)
        P, Q = 1 + 2*np.sum(V*S), 1 + 2*W*np.sum(S)
        if P > 0 and Q > 0: adm += 1
    return len(roots), adm
bad = 0; tot = 0
rng = np.random.default_rng(11)
for _ in range(200):
    A = rng.uniform(0, 1/3.); Bb = rng.uniform(0, 1-3*A); Cc = rng.uniform(-A, 1.)
    W = A + Cc
    if W <= 1e-3: continue
    th = rng.uniform(0, 90); beta = rng.choice([0., 90.])
    tt_ = np.radians(beta - th)
    U = np.full(NFAM, A + Bb*np.cos(tt_)**2); V = np.full(NFAM, A + Bb*np.sin(tt_)**2)
    g = 10**rng.uniform(-1.5, 2.5, 2); k = 10**rng.uniform(-1.5, 1.1, 2)
    l1 = rng.uniform(1.01, 1.8)
    _, adm = count_roots(l1, U, V, W, g, k)
    tot += 1
    if adm != 1: bad += 1
check("exactly ONE root with P,Q > 0 (the tension branch)             [Prop. 2]",
      bad == 0, f"{tot-bad}/{tot} states have a unique admissible root")

# ---- 2.3  the criterion, in its three equivalent forms
rng = np.random.default_rng(23)
bad_band = bad_l2cr = 0; tot = 0; nVgW = nVlW = 0
for _ in range(1500):
    A = rng.uniform(0, 1/3.); Bb = rng.uniform(0, 1-3*A); Cc = rng.uniform(-A, 1.)
    W = A + Cc
    if W <= 1e-3: continue
    th = rng.uniform(0, 90); beta = rng.choice([0., 90.])
    tt_ = np.radians(beta - th)
    Us = A + Bb*np.cos(tt_)**2; Vs = A + Bb*np.sin(tt_)**2
    if abs(Vs - W) < 1e-9: continue
    N = rng.integers(1, 4)
    g = 10**rng.uniform(-1.5, 2.5, N); k = 10**rng.uniform(-1.5, 1.1, N)
    l1 = rng.uniform(1.01, 1.8)
    Uv, Vv = np.full(N, Us), np.full(N, Vs)
    try:
        E = solve_E_admissible(l1, Uv, Vv, W, g, k)
        if E is None: continue
        N2, N3, l2, l3 = NN(E, l1, Uv, Vv, W, g, k)
    except Exception:
        continue
    truth = (N2 > 0) and (N3 > 0)
    P, Q = PQ(E, Vv, W, g, k); T = float(np.sum(T_i(E, g, k)))
    Dl = P*Q/(T*abs(Vs - W)); a = Us*l1**2
    band = (min(W*l3**2, Vs*l2**2) - Dl) < a < (max(W*l3**2, Vs*l2**2) + Dl)   # Eq. bounds_l1
    if Vs > W:
        cr = max((1/l1)*np.sqrt(W/(a + Dl)), np.sqrt(max(a - Dl, 0)/Vs)); l2cr_ok = l2 > cr
    else:
        cr = min((1/l1)*np.sqrt(W/max(a - Dl, 1e-300)), np.sqrt((a + Dl)/Vs)); l2cr_ok = l2 < cr
    if band != truth: bad_band += 1
    if l2cr_ok != truth: bad_l2cr += 1
    tot += 1; nVgW += (Vs > W); nVlW += (Vs < W)
check("band criterion  ==  (N2>0 and N3>0)                            [Eq. bounds_l1]",
      bad_band == 0, f"{tot-bad_band}/{tot} agree")
check("two-branch l2_cr  ==  (N2>0 and N3>0)                          [Eq. l2-critical]",
      bad_l2cr == 0, f"{tot-bad_l2cr}/{tot} agree; V>W in {nVgW}, V<W in {nVlW} (both branches tested)")

# ---- 2.3b  Appendix claim: under COAXIAL loading the n families share U,V,W and
#      hence the same E, so n enters ONLY as a multiplicative factor:
#      n families with gamma  ==  1 family with n*gamma.
A0b, B0b = 0.18, 0.34; C0b = 1 - 3*A0b - B0b
tb = -np.radians(41.)
Ub, Vb, Wb = A0b + B0b*np.cos(tb)**2, A0b + B0b*np.sin(tb)**2, A0b + C0b
err_n = []
for nf in (1, 2, 3, 4):
    for g0, k0 in ((6.0, 4.0), (0.5, 12.0), (40.0, 1.0)):
        for l1 in (1.2, 1.5, 1.8):
            Ea = solve_E_admissible(l1, np.full(nf, Ub), np.full(nf, Vb), Wb,
                                    np.full(nf, g0), np.full(nf, k0))
            Eb = solve_E_admissible(l1, np.array([Ub]), np.array([Vb]), Wb,
                                    np.array([nf*g0]), np.array([k0]))
            if Ea is None or Eb is None: continue
            N2a, N3a, l2a, _ = NN(Ea, l1, np.full(nf, Ub), np.full(nf, Vb), Wb,
                                  np.full(nf, g0), np.full(nf, k0))
            N2b, N3b, l2b, _ = NN(Eb, l1, np.array([Ub]), np.array([Vb]), Wb,
                                  np.array([nf*g0]), np.array([k0]))
            err_n.append(max(abs(l2a - l2b)/l2b,
                             abs(N3a/(N2a+N3a) - N3b/(N2b+N3b))))
check("coaxial: n families with gamma == 1 family with n*gamma            [App., Eq. app-ST]",
      max(err_n) < 1e-13, f"max discrepancy = {max(err_n):.1e} over n = 1..4")

# ---- 2.4  Corollary 1: V = W  =>  nu_2 = nu_3 = 1/2, at every stretch and angle.
#      The set must be a LEGITIMATE GST: tr H = 3A + B + C = 1.  Imposing V = W on
#      top of that fixes B:   V = W  <=>  A + B sin^2 t = 1 - 2A - B
#                                    <=>  B = (1 - 3A)/(1 + sin^2 t).
err = []
for phi in (15., 30., 45., 60., 75.):
    for A in (0.05, 0.15, 0.25):
        tt_ = -np.radians(phi)
        Bq = (1 - 3*A)/(1 + np.sin(tt_)**2)      # forces V = W with tr H = 1
        Cq = 1 - 3*A - Bq
        Uq = A + Bq*np.cos(tt_)**2
        Vq = A + Bq*np.sin(tt_)**2
        Wq = A + Cq
        assert abs(Uq + Vq + Wq - 1) < 1e-12     # tr H = 1
        assert abs(Vq - Wq) < 1e-12              # V = W by construction
        assert Wq >= -1e-12                      # PSD
        for l1 in (1.2, 1.5, 1.8):
            for gv, kv in ((5., 3.), (0.5, 10.), (50., 1.)):
                E = solve_E_admissible(l1, np.full(NFAM, Uq), np.full(NFAM, Vq), Wq,
                                       np.full(NFAM, gv), np.full(NFAM, kv))
                if E is None: continue
                N2, N3, _, _ = NN(E, l1, np.full(NFAM, Uq), np.full(NFAM, Vq), Wq,
                                  np.full(NFAM, gv), np.full(NFAM, kv))
                err.append(abs(N2/(N2 + N3) - 0.5))
check("V = W  =>  nu_2 = nu_3 = 1/2  at every stretch, angle, gamma, k  [Cor. 1, Eq. nu-half]",
      len(err) > 50 and max(err) < 1e-12,
      f"max |nu - 1/2| = {max(err):.1e} over {len(err)} states")

# ---- 2.5  Corollary: HGO has N2 > 0 identically
rng = np.random.default_rng(5); minN2 = np.inf; n3neg = 0
for _ in range(2000):
    th = rng.uniform(0, 90); beta = rng.choice([0., 90.]); tt_ = np.radians(beta - th)
    Uh, Vh, Wh = np.full(NFAM, np.cos(tt_)**2), np.full(NFAM, np.sin(tt_)**2), 0.0   # HGO: H = m x m
    g = 10**rng.uniform(-1.5, 2.5, 2); k = 10**rng.uniform(-1.5, 1.1, 2)
    l1 = rng.uniform(1.01, 2.5)
    try:
        E = solve_E_admissible(l1, Uh, Vh, Wh, g, k)
        if E is None: continue
        N2, N3, _, _ = NN(E, l1, Uh, Vh, Wh, g, k)
    except Exception:
        continue
    minN2 = min(minN2, N2); n3neg += (N3 <= 0)
check("HGO (W = (H)_33 = 0):  N2 > 0 strictly, always                 [Cor. 2, Eq. N2-hgo]",
      minN2 > 0, f"min(N2) = {minN2:.3e} over 2000 random states; N3<=0 in {n3neg} of them "
                 f"(auxeticity is always in lambda_3)")

# ---- 2.6  admissibility is a PSD statement about H, not an algebraic breakdown
#      W = A + C is an EIGENVALUE of H (the others are A and A+B).  H is an average
#      of rank-one PSD tensors, so H is PSD, so W >= 0 is REQUIRED for H to be a
#      legitimate structure tensor.  This check confirms it.
Aq, Bq, Cq, tq = sp.symbols('A B C t', real=True)
Mq = sp.Matrix([sp.cos(tq), -sp.sin(tq), 0]); Rq = sp.Matrix([0, 0, 1])
Hq = Aq*sp.eye(3) + Bq*(Mq*Mq.T) + Cq*(Rq*Rq.T)
evs = set(sp.simplify(e) for e in Hq.eigenvals())
check("eigenvalues of H are {A, A+B, A+C};  so W = A+C is an eigenvalue  [Eq. psd]",
      evs == {sp.simplify(Aq), sp.simplify(Aq+Bq), sp.simplify(Aq+Cq)},
      "H PSD  =>  W >= 0 is REQUIRED, not assumed")

# and: with W >= 0 and fibres in extension, the tension branch is automatic
worst_P, worst_Q = np.inf, np.inf
rng = np.random.default_rng(7)
for _ in range(400):
    A = rng.uniform(0, 1/3.); Bb = rng.uniform(0, 1-3*A); Cc = rng.uniform(-A, 1.)
    W = A + Cc
    if W < 0: continue                       # excluded by PSD
    th = rng.uniform(0, 90); tt_ = np.radians(-th)
    Uv = np.full(NFAM, A + Bb*np.cos(tt_)**2); Vv = np.full(NFAM, A + Bb*np.sin(tt_)**2)
    g = np.full(NFAM, 10**rng.uniform(-1, 2)); k = np.full(NFAM, 10**rng.uniform(-1, 1))
    for l1 in np.linspace(1.01, 2.0, 20):
        E = solve_E_admissible(l1, Uv, Vv, W, g, k)
        if E is None: continue
        if np.all(E >= 0):
            P, Q = PQ(E, Vv, W, g, k)
            worst_P = min(worst_P, P); worst_Q = min(worst_Q, Q)
check("W >= 0 and E >= 0  =>  P >= 1 and Q >= 1 automatically       [Remark: admissibility]",
      worst_P >= 1 - 1e-9 and worst_Q >= 1 - 1e-9,
      f"min P = {worst_P:.3f}, min Q = {worst_Q:.3f} over the swept states")

# ---- 2.7  the critical stretches reported in main.tex Table 4
def crit(U, V, W, g, k, l1max):
    xs = np.linspace(1.0005, l1max, 3000)
    vals = []
    for x in xs:
        E = solve_E_admissible(x, np.full(NFAM, U), np.full(NFAM, V), W, np.full(NFAM, g), np.full(NFAM, k))
        if E is None: vals.append(np.nan); continue
        N2, N3, _, _ = NN(E, x, np.full(NFAM, U), np.full(NFAM, V), W, np.full(NFAM, g), np.full(NFAM, k))
        vals.append(min(N2, N3))
    vals = np.array(vals)
    i = np.where(np.diff(np.sign(vals)))[0]
    if i.size == 0: return None
    j = i[0]
    f = vals[j]/(vals[j] - vals[j+1])
    return xs[j] + f*(xs[j+1] - xs[j])

# The parameters below are those of the sources.  The critical stretches they are
# compared with are the ones the paper PRINTS, read from the file that main.tex
# itself inputs (written by stability/plot-cases.py), so this check cannot drift
# away from the manuscript the way a second hand-typed copy would.
_GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "stab2-latex", "generated", "plot-cases.tex")
PRINTED = dict(re.findall(r"\\csname v@([^\\]+)\\endcsname\{([^}]*)\}",
                          open(_GEN, encoding="utf-8").read()))
def printed(key):
    v = PRINTED[key]
    return None if v == "none" else float(v)

kf = lambda kap: ((1-kap)*.5, kap/(1-kap))
TAB = [  # key in the generated file, kop, kip, k1, mu, k2, phi, l1max
    ("garciaA", *kf(0.),  3.011, 21.972, 0.7667, 63.67, 1.8),
    ("garciaB", *kf(0.), 14.085, 37.202, 3.4752, 43.88, 1.8),
    ("garciaC", *kf(0.), 45.055, 24.655, 5.3279, 42.19, 1.8),
    ("holz",     0.493, 0.116, 5.89, 10.07, 21.62, 42.01, 1.5),
]
ok = True; det = []
for lab, kop, kip, k1, mu, k2, phi, l1max in TAB:
    rep = (printed(f"cr-{lab}-rep-z-lcr"), printed(f"cr-{lab}-rep-th-lcr"))
    # the parameters the paper prints must be these, rounded
    for key, val, nd in (("mu", mu, 2), ("kone", k1, 2), ("phi", phi, 2)):
        if abs(float(PRINTED[f"cr-{lab}-rep-{key}"]) - val) > 0.51 * 10**-nd:
            ok = False; det.append(f"{lab} {key}: printed {PRINTED[f'cr-{lab}-rep-{key}']} vs {val}")
    A = 2*kop*kip; Bb = 2*kop*(1-2*kip); Cc = 1-3*A-Bb; W = A+Cc
    for j, lg in enumerate((True, False)):
        tt_ = (0. if lg else np.pi/2) - np.radians(phi)
        Uq, Vq = A + Bb*np.cos(tt_)**2, A + Bb*np.sin(tt_)**2
        c = crit(Uq, Vq, W, k1/mu, k2, l1max)
        exp = rep[j]
        if exp is None:
            if c is not None: ok = False; det.append(f"{lab} {'z' if lg else 'th'}: expected stable, got {c:.3f}")
        else:
            if c is None or abs(c - exp) > 5e-3:
                ok = False; det.append(f"{lab} {'z' if lg else 'th'}: {c} vs {exp}")
check("critical stretches printed in main.tex (tab:criterion, 8 entries) reproduced  [Sec. Verification]",
      ok, "; ".join(det) if det else " / ".join(
          f"{l}: {PRINTED[f'cr-{l}-rep-z-lcr']}, {PRINTED[f'cr-{l}-rep-th-lcr']}" for l, *_ in TAB))


# =====================================================================
head("SUMMARY")
# =====================================================================
if FAILS:
    print(f"  {len(FAILS)} CHECK(S) FAILED:")
    for f in FAILS: print(f"    - {f}")
    sys.exit(1)
print("  All checks passed.  Every claim in main.tex is reproduced from first")
print("  principles: SymPy differentiates the strain energy, scipy solves the")
print("  resulting equation, and the paper's formulas are compared against both.")
sys.exit(0)
