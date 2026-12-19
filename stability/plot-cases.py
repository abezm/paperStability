"""Single merged figure for the study cases.

One row per study case, four columns:
  (a) uniaxial Cauchy stress vs the experimental data  -> the fit is not the issue
  (b) width stretch l2
  (c) thickness stretch l3                             -> the pathology: l3 turns UP
  (d) the incremental Poisson function nu_2 = N_2/D    -> the criterion

Because nu_2 + nu_3 = 1, the two curves are reflections of one another about 1/2, so
only nu_2 is plotted.  Non-auxetic  <=>  nu_2 stays inside the unit band [0, 1].

A curve leaving through the TOP and a curve leaving through the BOTTOM are the SAME
event, not two: nu_2 > 1 is identical to nu_3 < 0.  The auxetic stretch is always the
one whose Poisson function goes NEGATIVE, since nu_k = -dln(lambda_k)/dln(lambda_1) and
nu_k < 0 means lambda_k GROWS under tension.  The exit through the top is its partner:
nu_2 > 1 says lambda_2 contracts faster than isochoric, which is what must happen when
lambda_3 expands.
"""
import os
import json
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
import importlib.util as iu

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_s = iu.spec_from_file_location("hr", os.path.join(_ROOT, "hyperbolic-reduction.py"))
hr = iu.module_from_spec(_s); _s.loader.exec_module(hr)

# ---------------------------------------------------------------------------
# Number of fibre families.  Two is the standard symmetric pair of arterial
# modelling, but nothing here depends on it: every routine below infers n from
# the length of the (gamma, k) arrays.  Under COAXIAL loading the n families
# share U, V and W, hence the same fibre strain E, so n enters only as a
# multiplicative factor: n families with gamma == 1 family with n*gamma
# (verified in verify-paper.py).
# ---------------------------------------------------------------------------
NFAM = 2


def _AB(**kw):
    """Structural constants.  Accepts either (kop, kip), or kappa, or A and B
    directly."""
    if 'A' in kw:
        A, B = kw['A'], kw['B']
    elif 'kappa' in kw:
        A, B = kw['kappa'], 1. - 3. * kw['kappa']
    else:
        A = 2 * kw['kop'] * kw['kip']
        B = 2 * kw['kop'] * (1 - 2 * kw['kip'])
    return dict(A=A, B=B, C=1. - 3. * A - B,
                mu=kw['mu'], k1=kw['k1'], k2=kw['k2'], phi=kw['phi'])


def _rec(key):
    # Recalibrated set: constrained-optimum.py, at full precision.
    c = json.load(open(os.path.join(_ROOT, 'stability/constrained-optima.json')))[key]
    return _AB(kop=c['kop'], kip=c['kip'], k1=c['k1'], mu=c['mu'], k2=c['k2'], phi=c['phi'])


# Each case: (label, source of the EXPERIMENTAL DATA, auxetic set, non-auxetic set,
#             what the two sets are, long file, circ file, l1max, stress ceiling)
#
# Line style carries the VERDICT, not the provenance: dashed is the auxetic set and
# solid the non-auxetic one, in every row.  The published set is the auxetic one and
# the non-auxetic set was recalibrated here.
CASES = [
    ("García-Herrera et al. (2012), group A", "García-Herrera et al. (2012)",
     _AB(kop=0.5, kip=0.0, k1=3.011,  mu=21.972, k2=0.7667, phi=63.67),
     _rec('garciaA'),
     ("as published", "recalibrated here"),
     "exp_data/garcia12/A_L.txt", "exp_data/garcia12/A_C.txt", 1.8, 600),
    ("García-Herrera et al. (2012), group B", "García-Herrera et al. (2012)",
     _AB(kop=0.5, kip=0.0, k1=14.085, mu=37.202, k2=3.4752, phi=43.88),
     _rec('garciaB'),
     ("as published", "recalibrated here"),
     "exp_data/garcia12/B_L.txt", "exp_data/garcia12/B_C.txt", 1.8, 800),
    ("García-Herrera et al. (2012), group C", "García-Herrera et al. (2012)",
     _AB(kop=0.5, kip=0.0, k1=45.055, mu=24.655, k2=5.3279, phi=42.19),
     _rec('garciaC'),
     ("as published", "recalibrated here"),
     "exp_data/garcia12/C_L.txt", "exp_data/garcia12/C_C.txt", 1.8, 800),
    ("Holzapfel et al. (2015), adventitia", "Holzapfel et al. (2015)",
     _AB(kop=0.493, kip=0.116, k1=5.89, mu=10.07, k2=21.62, phi=42.01),
     _rec('holz'),
     ("as published", "recalibrated here"),
     "exp_data/holz15-new/long.csv", "exp_data/holz15-new/circ.csv", 1.5, 120),
]

def structure(p, longitudinal):
    A, B, C = p['A'], p['B'], p['C']
    t = (0. if longitudinal else np.pi / 2) - np.radians(p['phi'])
    return A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C

def path(p, longitudinal, l1v):
    U, V, W = structure(p, longitudinal)
    g = np.full(NFAM, p['k1'] / p['mu']); k = np.full(NFAM, p['k2'])
    s1, l2s, l3s, nu3 = [], [], [], []
    for l1 in l1v:
        N2, N3, l2, l3 = hr.N2_N3(l1, U, V, W, g, k)
        E = hr.solve_l2(l1, U, V, W, g, k)[2]
        S = hr.Sh_i(np.full(NFAM, E), g, k)
        # sigma_1 = l1^2 S11 - l3^2 S33  (non-dimensional; x mu for kPa)
        S11 = 1 + 2 * np.sum(U * S); S33 = 1 + 2 * W * np.sum(S)
        s1.append((l1**2 * S11 - l3**2 * S33) * p['mu'])
        l2s.append(l2); l3s.append(l3); nu3.append(N3 / (N2 + N3))
    return map(np.array, (s1, l2s, l3s, nu3))

fig, ax = plt.subplots(len(CASES), 4, figsize=(fs.width(1.0), 1.65 * len(CASES)))
BLUE, RED = '#1f77b4', '#d62728'

# Encoding, used consistently in EVERY panel:
#    colour     = loading direction   (blue = longitudinal z, red = circumferential theta)
#    line style = the VERDICT         (dashed = auxetic set, solid = non-auxetic set)
# lambda_2, lambda_3 and nu_2 each have their own panel.

for i, (lab, datasrc, aux, nonaux, whichis, fl, fc, l1max, smax) in enumerate(CASES):
    l1v = np.linspace(1.001, l1max, 350)
    a0, a1, a2, a3 = ax[i]

    a3.axhspan(0, 1, color='#2ca02c', alpha=0.07)
    a3.axhline(0, color='k', lw=fs.LW_AUX); a3.axhline(1, color='k', lw=fs.LW_AUX)
    a3.axhline(0.5, color='gray', ls=':', lw=fs.LW_AUX)
    a1.axhline(1, color='k', lw=fs.LW_AUX, ls=':')
    a2.axhline(1, color='k', lw=fs.LW_AUX, ls=':')

    for dat, col in ((fl, BLUE), (fc, RED)):
        d = np.loadtxt(os.path.join(_HERE, dat))
        a0.plot(d[:, 0], d[:, 1], 'o', ms=3.2, mfc='none', mec=col, mew=fs.LW_AUX, alpha=.7)

    for p, ls in ((aux, '--'), (nonaux, '-')):
        for lg, col in ((True, BLUE), (False, RED)):
            s1, l2s, l3s, n3 = path(p, lg, l1v)
            a0.plot(l1v, s1, ls, color=col, lw=fs.LW)
            a1.plot(l1v, l2s, ls, color=col, lw=fs.LW)
            a2.plot(l1v, l3s, ls, color=col, lw=fs.LW)
            a3.plot(l1v, 1 - n3, ls, color=col, lw=fs.LW)                # nu_2 = 1 - nu_3
            # nu_3 through zero is nu_2 through one
            for j in np.where(np.diff(np.sign(n3)))[0]:
                a3.plot(l1v[j], 1, 's', color=col, ms=fs.MS, mec='w', mew=fs.LW_AUX, zorder=6)
                # the value goes below the band, where no curve runs, at the foot of a
                # dotted drop line; the two directions sit on either side of their lines
                a3.plot([l1v[j]] * 2, [1, -0.3], ':', color=col, lw=fs.LW_AUX, zorder=4)
                a3.annotate(f'{l1v[j]:.2f}', (l1v[j], -0.3), xytext=(-2 if lg else 2, 0),
                            textcoords='offset points', va='center',
                            ha='right' if lg else 'left',
                            fontsize=fs.FONT, color=col, fontweight='bold')

    # --- case name and the PROVENANCE OF THE DATA, inside the panel
    row = lab.split(', ')[-1]            # the caption gives the sources of the rows
    a0.text(0.04, 0.95, row[0].upper() + row[1:], transform=a0.transAxes, ha='left', va='top',
            fontsize=fs.FONT, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.7', lw=fs.LW_AUX, alpha=.9))


    # --- ticks land exactly on the corners
    step = 0.4 if abs(round((l1max - 1) / 0.4) * 0.4 - (l1max - 1)) < 1e-9 else 0.25
    xt = np.round(np.arange(1.0, l1max + 1e-9, step), 2)
    for a in (a0, a1, a2, a3):
        a.set_xlim(1.0, l1max); a.set_xticks(xt)
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda x, _: ('%.2f' % x)[:-1] if ('%.2f' % x).endswith('0') else '%.2f' % x))
        a.tick_params(labelsize=fs.FONT)
        a.grid(alpha=.22)
        a.set_xlabel(r'$\lambda_1$', fontsize=fs.LABEL)   # ranges differ per row: label every row
    a0.set_ylim(0, smax); a0.set_yticks(np.linspace(0, smax, 5))
    a0.set_ylabel(r'$\sigma_1$  [kPa]', fontsize=fs.LABEL)
    for a, q in ((a1, r'$\lambda_2$'), (a2, r'$\lambda_3$')):
        a.set_ylim(0.3, 1.3); a.set_yticks(np.arange(0.3, 1.31, 0.2))
        a.set_ylabel(q, fontsize=fs.LABEL)
    a3.set_ylim(-0.5, 1.5); a3.set_yticks(np.arange(-0.5, 1.51, 0.5))
    a3.set_ylabel(r'$\nu_2$', fontsize=fs.LABEL)

    if i == 0:
        a0.set_title('(a) stress', fontsize=fs.LABEL)
        a1.set_title('(b) width', fontsize=fs.LABEL)
        a2.set_title('(c) thickness', fontsize=fs.LABEL)
        a3.set_title('(d) Poisson function', fontsize=fs.LABEL)

h = [plt.Line2D([], [], color='k', ls='--', lw=fs.LW, label='auxetic set'),
     plt.Line2D([], [], color='k', ls='-',  lw=fs.LW, label='non-auxetic set'),
     plt.Line2D([], [], color=BLUE, lw=fs.LW, label=r'longitudinal ($z$)'),
     plt.Line2D([], [], color=RED,  lw=fs.LW, label=r'circumferential ($\theta$)'),
     plt.Line2D([], [], color='gray', marker='o', ls='none', mfc='none', label='experiment')]
fig.legend(handles=h, loc='lower center', ncol=5, fontsize=fs.FONT,
           bbox_to_anchor=(0.5, -0.004), frameon=False, columnspacing=1.4)
plt.tight_layout(rect=[0, 0.035, 1, 1])
plt.savefig(os.path.join(_ROOT, 'stability/cases.png'), dpi=140)
plt.savefig(os.path.join(_ROOT, 'stab2-latex/figs/cases.pdf'))
print('wrote stability/cases.png and stab2-latex/figs/cases.pdf')

# ---------------------------------------------------------------------------
# Values read by the manuscript (stab2-latex/generated/plot-cases.tex): Table recal,
# Table criterion, the recalibrated rows of Table allsets, and the numbers quoted
# from them in the text.  Critical stretches follow Eq. l1cr: test the origin, march a
# uniform grid over the experimental range, then bisect to 1e-9.
# ---------------------------------------------------------------------------
import texvals as tv

def l1cr(p, lg, l1max, ngrid=2000):
    U, V, W = structure(p, lg)
    g = np.full(NFAM, p['k1'] / p['mu']); k = np.full(NFAM, p['k2'])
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

KEY = ['garciaA', 'garciaB', 'garciaC', 'holz']
T = {}
gap_rep, gap_rec, W_rec = [], [], []
for key, (lab, datasrc, aux, nonaux, whichis, fl, fc, l1max, smax) in zip(KEY, CASES):
    T[f"cr-{key}-lmax"] = tv.fmt(l1max, 2)
    for tag, p in (('rep', aux), ('rec', nonaux)):
        pre = f"cr-{key}-{tag}"
        T[f"{pre}-mu"], T[f"{pre}-kone"], T[f"{pre}-ktwo"] = tv.fmt(p['mu'], 2), tv.fmt(p['k1'], 2), tv.fmt(p['k2'], 2 if p['k2'] >= 10 else 3)
        T[f"{pre}-A"], T[f"{pre}-B"], T[f"{pre}-phi"] = tv.fmt(p['A'], 3), tv.fmt(p['B'], 3), tv.fmt(p['phi'], 2)
        T[f"{pre}-phione"] = tv.fmt(p['phi'], 1)
        W = p['A'] + p['C']
        T[f"{pre}-W"] = tv.fmt(W, 3)
        kop = (2 * p['A'] + p['B']) / 2                  # inverse of A = 2 kop kip, B = 2 kop (1 - 2 kip)
        T[f"{pre}-kop"] = tv.fmt(kop, 3)
        T[f"{pre}-kip"] = tv.fmt(p['A'] / (2 * kop), 3) if kop > 0 else "--"
        if tag == 'rec':
            W_rec.append(W)
        for lg, d in ((True, 'z'), (False, 'th')):
            U, V, Wd = structure(p, lg)
            c = l1cr(p, lg, l1max)
            T[f"{pre}-{d}-V"], T[f"{pre}-{d}-W"] = tv.fmt(V, 4), tv.fmt(Wd, 4)
            T[f"{pre}-{d}-VmW"] = f"{V - Wd:+.4f}"
            T[f"{pre}-{d}-branch"] = "$V>W$" if V > Wd else "$V<W$"
            T[f"{pre}-{d}-lcr"] = tv.fmt(c, 3) if c else "none"
            T[f"{pre}-{d}-lcrtwo"] = tv.fmt(c, 2) if c else "none"
            (gap_rep if tag == 'rep' else gap_rec).append(abs(V - Wd))
# Ordering test against the secant ratios of Skacel and Bursa (2022): an out-of-plane
# ratio above 1/2 needs W > V.  Count the recalibrated sets that meet it in both directions.
_both = [key for key, *_ in [(c,) for c in ("garciaA", "garciaB", "garciaC", "holz")]
         if all(float(T[f"cr-{key}-rec-{d}-W"]) > float(T[f"cr-{key}-rec-{d}-V"]) for d in ("z", "th"))]
T["cr-nrec-WgtV-both-word"] = tv.word(len(_both))
T["cr-rec-WgtV-both"] = ", ".join(_both)
T["cr-gap-rep-min"] = tv.fmt(np.floor(1000 * min(gap_rep)) / 1000, 3)
T["cr-gap-rec-max"] = tv.fmt(np.ceil(1000 * max(gap_rec)) / 1000, 3)
cth = abs(np.subtract(*structure(CASES[2][3], False)[1:]))
T["cr-garciaC-rec-th-absVmW"] = f"{cth / 10 ** np.floor(np.log10(cth)):.0f}\\times10^{{{int(np.floor(np.log10(cth)))}}}"
T["cr-Wrec-min"] = tv.fmt(np.floor(100 * min(W_rec)) / 100, 2)
T["cr-Wrec-max"] = tv.fmt(np.ceil(100 * max(W_rec)) / 100, 2)
# The penalty acts only over the fitted range.  Check the recalibrated sets beyond it
# with a finite criterion along the whole extended path.
L1_BEYOND = 3.0
for key, (lab, datasrc, aux, nonaux, whichis, fl, fc, l1max, smax) in zip(KEY, CASES):
    for lg in (True, False):
        U, V, Wd = structure(nonaux, lg)
        g = np.full(NFAM, nonaux['k1'] / nonaux['mu']); k = np.full(NFAM, nonaux['k2'])
        assert all(np.isfinite(hr.N2_N3(x, U, V, Wd, g, k)[:2]).all()
                   for x in np.linspace(1.0, L1_BEYOND, 300)), (key, lg)
        assert l1cr(nonaux, lg, L1_BEYOND, ngrid=3000) is None, (key, lg)
T["cr-rec-beyond-lmax"] = tv.fmt(L1_BEYOND, 0)
tv.emit("plot-cases", T)
