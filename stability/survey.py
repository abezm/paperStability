"""Apply the criterion to PUBLISHED parameter sets.  No refitting: every set is
taken verbatim from its source and only evaluated.

Angle convention.  Throughout, t is the angle between the mean fibre direction
and the LOADING axis, so that for a longitudinal specimen t = -phi and for a
circumferential one t = pi/2 - phi.  Sources that quote the angle from the
circumferential direction (Holzapfel 2015: alpha; Gasser 2006: gamma; Canales
2023: theta) are converted with phi = 90 - angle.  The conversion is checked
below by refitting nothing and simply reporting both readings where it matters.

Note that for any set with W = 0 -- i.e. HGO, or GHO with kappa = 0, or HNO with
kappa_op = 1/2 -- auxeticity is unavoidable REGARDLESS of the angle, gamma and k
(Corollary: N2 > 0 identically, so only N3 can fail, and it always does).  Those
rows are therefore immune to any ambiguity in the angle convention.
"""
import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from scipy.optimize import brentq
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

def ABC(model, **kw):
    if model == 'HGO':
        return 0., 1., 0.
    if model == 'GHO':
        k = kw['kappa']; return k, 1 - 3 * k, 0.
    if model == 'HNO':
        kop, kip = kw['kop'], kw['kip']
        A = 2 * kop * kip; B = 2 * kop * (1 - 2 * kip)
        return A, B, 1 - 3 * A - B
    raise ValueError(model)


def crit_end(U, V, W, gam, k2, l1max, onset, n=NFAM):
    """First stretch after the onset at which the criterion holds again, inside the
    reported range, or None.  For W > 0 every auxetic interval is bounded (Corollary
    large), and this is where it closes."""
    if onset is None:
        return None
    g = np.full(n, gam); k = np.full(n, k2)
    xs = np.linspace(onset + 1e-3, l1max, 900)
    v = np.array([min(hr.N2_N3(x, U, V, W, g, k)[:2]) for x in xs])
    idx = np.where(v > 0.)[0]
    if idx.size == 0:
        return None
    i = idx[0]
    if i == 0:
        return xs[0]
    f = v[i - 1] / (v[i - 1] - v[i])
    return xs[i - 1] + f * (xs[i] - xs[i - 1])


def crit(U, V, W, gam, k2, l1max, n=NFAM):
    g = np.full(n, gam); k = np.full(n, k2)
    xs = np.linspace(1.002, l1max, 900)
    v = []
    for x in xs:
        try:
            N2, N3, _, _ = hr.N2_N3(x, U, V, W, g, k)
            v.append(min(N2, N3))
        except Exception:
            v.append(np.nan)
    v = np.array(v)
    # A set can be auxetic ALREADY at the origin: for W = 0, N3(1) = 1 + sum_i 2 gamma_i
    # V (V - U), which is negative when the fibres are stiff and lie closer to the load
    # axis than to the transverse one.  Looking only for a sign change misses exactly
    # that case and reports it, wrongly, as non-auxetic.
    if np.isfinite(v[0]) and v[0] <= 0.:
        return xs[0]
    idx = np.where(np.diff(np.sign(v)))[0]
    if idx.size == 0:
        return None
    i = idx[0]
    f = v[i] / (v[i] - v[i + 1])
    return xs[i] + f * (xs[i + 1] - xs[i])


# ---------------------------------------------------------------------------
# PUBLISHED SETS.  Every number is taken from the cited source.
#   name, source, model, mu[kPa], k1[kPa], k2, dispersion kwargs,
#   phi [deg, from the LOADING axis], l1max (the strain range of that study)
# ---------------------------------------------------------------------------
SETS = [
    # --- Garcia-Herrera et al. (2012), thoracic aorta, HGO.  phi as reported.
    ("García A (newborn)",  "García 2012",     'HGO', 21.972,   3.011, 0.7667, {},                          63.67, 1.80),
    ("García B (young)",    "García 2012",     'HGO', 37.202,  14.085, 3.4752, {},                          43.88, 1.80),
    ("García C (adult)",    "García 2012",     'HGO', 24.655,  45.055, 5.3279, {},                          42.19, 1.80),
    # --- Holzapfel et al. (2015), table 4: c, k1, k2, kip, kop, alpha=47.99 from circ.
    ("Abdominal aorta adv.", "Holzapfel 2015", 'HNO', 10.07,    5.89, 21.62,  dict(kop=0.493, kip=0.116), 90 - 47.99, 1.50),
    # --- Gasser et al. (2006), iliac adventitial strip: c, k1, k2, gamma=49.98 from circ.
    ("Iliac adv., $\\kappa=0.226$", "Gasser 2006", 'GHO', 7.64,   996.6, 524.6,  dict(kappa=0.226), 90 - 49.98, 1.20),
    ("Iliac adv., $\\kappa=0$ (comparative)", "Gasser 2006", 'GHO', 7.64, 996.6, 524.6, dict(kappa=0.0), 90 - 49.98, 1.20),
    # --- Canales et al. (2023), x = (mu, kappa, k1, k2, theta).
    ("Set $x_2$",            "Canales 2023",   'GHO',  0.73,    13.9,  2.13,  dict(kappa=0.0),    90 - 48.1, 1.50),
    ("Set $x_1$",            "Canales 2023",   'GHO', 10.4,     30.6,  3.94,  dict(kappa=0.27),   90 - 61.3, 1.50),
    ("García C, refit",      "Canales 2023",   'GHO',  5.996,  307.27, 1.258, dict(kappa=0.2985), 90 - 72.07, 1.80),
    # --- Rivera et al. (2021), thoracic aorta, GHO, table 1.
    ("Thoracic aorta, CN",   "Rivera 2021",    'GHO', 16.25,    24.18, 0.233, dict(kappa=0.123), 46.38, 1.50),
    ("Thoracic aorta, MN",   "Rivera 2021",    'GHO', 16.58,    27.97, 0.757, dict(kappa=0.253), 49.23, 1.50),
    # --- Brito et al., esophagus, GHO, table 4 (Int/Ext/IT layers, CN/MN groups).
    ("Esophagus Int, CN",    "Brito et al.",   'GHO', 28.282,   78.206, 0.768, dict(kappa=0.183), 11.01, 1.50),
    ("Esophagus Ext, CN",    "Brito et al.",   'GHO',  4.742,   37.949, 0.001, dict(kappa=0.215), 26.80, 1.50),
    ("Esophagus IT, CN",     "Brito et al.",   'GHO', 11.710,    4.028, 0.006, dict(kappa=0.164), 21.54, 1.50),
    ("Esophagus Int, MN",    "Brito et al.",   'GHO', 32.289,   62.395, 0.455, dict(kappa=0.212), 16.91, 1.50),
    ("Esophagus Ext, MN",    "Brito et al.",   'GHO', 11.546,   22.541, 0.288, dict(kappa=0.255), 31.09, 1.50),
    ("Esophagus IT, MN",     "Brito et al.",   'GHO',  5.853,    6.939, 0.047, dict(kappa=0.147), 16.72, 1.50),
    # Laubrie et al. (2023), J Biomech 147:111457, Table 2 (control average).  Their
    # C1, C2, C3, kappa, phi map
    # onto GHO with kappa = A; verified by reproducing their Eq. (9) to 6e-14 kPa.
    #
    # l1max = 1.50, not the 1.93 the specimens were pulled to.  Their model carries
    # DAMAGE on top of the hyperelastic response, with a threshold Xi = 3.684, and the
    # hyperelastic part alone tracks the data only up to about l1 = 1.6 (pooled
    # R2 = 0.98 at l1 = 1.5, collapsing to 0.46 at l1 = 1.9 as the tissue softens).
    # Beyond the damage onset the purely hyperelastic criterion of this paper does not
    # apply, so the set is assessed on the range where it does.  The verdict does not
    # depend on the choice: it stays non-auxetic to l1 = 1.9 either way.
    ("Aorta, CTL",           "Laubrie 2023",   'GHO', 13.266,   53.472, 1.625, dict(kappa=0.285), 56.881, 1.50),
    # Annulus fibrosus of the intervertebral disc, HGO, as used by Momeni Shahraki et al.
    # (2015), Front Bioeng Biotechnol 3:69, Table 2 (uniaxial column), with C10, k1, k2
    # from O'Connell et al. (2009), J Biomech Eng 131:111007, and the two fibre families
    # taken as perfectly aligned (kappa = 0).
    #
    # C10 = 0.035 MPa -> mu = 2*C10 = 70 kPa;  k1 = 0.296 MPa = 296 kPa;  k2 = 65.
    # Fibres at +/-30 deg from the transverse (circumferential) plane, hence phi = 60 deg
    # from the axial direction.  kappa = 0 gives W = 0, so by the HGO corollary the verdict
    # is independent of the angle anyway, and it is also independent of whether the
    # neo-Hookean term is read as C10*(I1-3) or (mu/2)*(I1-3): both give N3(1) < 0.
    #
    # This set is auxetic AT ZERO STRAIN: N3(lambda_1 = 1) = 1 + sum_i 2*gamma_i*V*(V-U)
    # = -1.11 < 0.  l1max is therefore immaterial and is set to a nominal 1.10.
    ("Annulus fibrosus",     "Momeni 2015",    'HGO', 70.0,    296.0,  65.0,  {},                60.00, 1.10),
]

# ---------------------------------------------------------------------------
# Digits printed in Table allsets of the manuscript: mu, k1, k2, dispersion and phi
# as each source reports them, with phi converted where the source quotes the angle
# from the circumferential direction.  Every string must equal the number in SETS
# that the computation uses, so the table cannot drift from the code.
# ---------------------------------------------------------------------------
PRINTED = {
    "García A (newborn)":   ("21.972", "3.011",  "0.7667", {}, "63.67"),
    "García B (young)":     ("37.202", "14.085", "3.4752", {}, "43.88"),
    "García C (adult)":     ("24.655", "45.055", "5.3279", {}, "42.19"),
    "Abdominal aorta adv.": ("10.07",  "5.89",   "21.62",  dict(kop="0.493", kip="0.116"), "42.01"),
    "Iliac adv., $\\kappa=0.226$":           ("7.64", "996.6", "524.6", dict(kappa="0.226"), "40.02"),
    "Iliac adv., $\\kappa=0$ (comparative)": ("7.64", "996.6", "524.6", dict(kappa="0"), "40.02"),
    "Set $x_2$":            ("0.73",   "13.9",   "2.13",   dict(kappa="0"), "41.9"),
    "Set $x_1$":            ("10.4",   "30.6",   "3.94",   dict(kappa="0.27"), "28.7"),
    "García C, refit":      ("5.996",  "307.27", "1.258",  dict(kappa="0.2985"), "17.93"),
    "Thoracic aorta, CN":   ("16.25",  "24.18",  "0.233",  dict(kappa="0.123"), "46.38"),
    "Thoracic aorta, MN":   ("16.58",  "27.97",  "0.757",  dict(kappa="0.253"), "49.23"),
    "Esophagus Int, CN":    ("28.282", "78.206", "0.768",  dict(kappa="0.183"), "11.01"),
    "Esophagus Ext, CN":    ("4.742",  "37.949", "0.001",  dict(kappa="0.215"), "26.80"),
    "Esophagus IT, CN":     ("11.710", "4.028",  "0.006",  dict(kappa="0.164"), "21.54"),
    "Esophagus Int, MN":    ("32.289", "62.395", "0.455",  dict(kappa="0.212"), "16.91"),
    "Esophagus Ext, MN":    ("11.546", "22.541", "0.288",  dict(kappa="0.255"), "31.09"),
    "Esophagus IT, MN":     ("5.853",  "6.939",  "0.047",  dict(kappa="0.147"), "16.72"),
    "Aorta, CTL":           ("13.266", "53.472", "1.625",  dict(kappa="0.285"), "56.881"),
    "Annulus fibrosus":     ("70",     "296",    "65",     {}, "60"),
}
assert list(PRINTED) == [s[0] for s in SETS]
for name, src, model, mu, k1, k2, kw, phi, l1max in SETS:
    pm, pk1, pk2, pkw, pphi = PRINTED[name]
    assert (float(pm), float(pk1), float(pk2)) == (mu, k1, k2), name
    assert {key: float(val) for key, val in pkw.items()} == kw, name
    assert abs(float(pphi) - phi) < 1e-9, name

print(f"{'parameter set':30s} {'source':14s} {'model':5s} {'W':>7s}  "
      f"{'l1cr (z)':>9s} {'l1cr (th)':>10s}   verdict")
print("-" * 104)
rows = []
for name, src, model, mu, k1, k2, kw, phi, l1max in SETS:
    A, B, C = ABC(model, **kw)
    W = A + C
    cs = []
    for long_ in (True, False):
        t = (0. if long_ else np.pi / 2) - np.radians(phi)
        U, V = A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2
        cs.append(crit(U, V, W, k1 / mu, k2, l1max))
    aux = any(c is not None for c in cs)
    verdict = "AUXETIC" if aux else "non-auxetic"
    if W < 1e-9:
        verdict += "  (W=0: unavoidable, any angle)"
    f = lambda c: f"{c:.3f}" if c else "  --  "
    print(f"{name:30s} {src:14s} {model:5s} {W:7.4f}  {f(cs[0]):>9s} {f(cs[1]):>10s}   {verdict}")
    rows.append((name, src, model, W, cs[0], cs[1], aux, l1max))

n_aux = sum(r[6] for r in rows)
print("-" * 104)
print(f"\n{n_aux} of {len(rows)} published parameter sets are auxetic within their own reported strain range.")

# --- robustness: does the verdict survive the angle convention?
flips = 0
for name, src, model, mu, k1, k2, kw, phi, l1max in SETS:
    A, B, C = ABC(model, **kw); W = A + C
    if W < 1e-9:                      # angle-independent by the corollary
        continue
    vs = []
    for p in (phi, 90 - phi):
        cs = []
        for long_ in (True, False):
            t = (0. if long_ else np.pi / 2) - np.radians(p)
            cs.append(crit(A + B*np.cos(t)**2, A + B*np.sin(t)**2, W, k1/mu, k2, l1max))
        vs.append(any(c is not None for c in cs))
    if vs[0] != vs[1]:
        flips += 1
        print(f"   WARNING: verdict for '{name}' depends on the angle convention")
print(f"Angle-convention robustness: the verdict flips for {flips} of the sets with W > 0.")
w0 = [r for r in rows if r[3] < 1e-9]
print(f"{len(w0)} of them have W = 0, for which auxeticity is unavoidable at sufficient stretch")
print(f"   irrespective of the fibre angle and of the fibre stiffness (Corollary).")
wpos = [r for r in rows if r[3] >= 1e-9]
print(f"\nOf the {len(wpos)} sets with W > 0, {sum(r[6] for r in wpos)} are auxetic:")
for r in wpos:
    tag = "AUXETIC" if r[6] else "ok"
    print(f"   W = {r[3]:.4f}   {r[0]:32s} {tag}")

# LaTeX rows for the paper
print("\n% ---- LaTeX table rows ----")
for name, src, model, W, cz, ct, aux, l1max in rows:
    f = lambda c: f"{c:.2f}" if c else "--"
    print(f"{name} & {src} & {model} & {W:.3f} & {f(cz)} & {f(ct)} & "
          f"{'auxetic' if aux else 'non-auxetic'} \\\\")

# ---------------------------------------------------------------------------
# Values read by the manuscript (stab2-latex/generated/survey.tex).
# ---------------------------------------------------------------------------
import texvals as tv
_l = lambda c: tv.fmt(c, 2) if c else "--"
V = {}
for (name, src, model, mu, k1, k2, kw, phi, l1max), r in zip(SETS, rows):
    s = tv.slug(name)
    A, B, C = ABC(model, **kw)
    W = A + C
    V[f"sv-{s}-W"] = tv.fmt(W, 3)
    V[f"sv-{s}-lmax"] = tv.fmt(l1max, 2)
    V[f"sv-{s}-lz"], V[f"sv-{s}-lth"] = _l(r[4]), _l(r[5])
    V[f"sv-{s}-gamma"] = f"{k1 / mu:.0f}"
    # digits of Table allsets, as printed by the source (checked against SETS above)
    pm, pk1, pk2, pkw, pphi = PRINTED[name]
    V[f"sv-{s}-mu"], V[f"sv-{s}-kone"], V[f"sv-{s}-ktwo"] = pm, pk1, pk2
    V[f"sv-{s}-phi"] = pphi
    V.update({f"sv-{s}-{key}": val for key, val in pkw.items()})
    for long_, c, tag in ((True, r[4], "lzend"), (False, r[5], "lthend")):
        t = (0. if long_ else np.pi / 2) - np.radians(phi)
        U, Vv = A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2
        V[f"sv-{s}-{tag}"] = _l(crit_end(U, Vv, W, k1 / mu, k2, l1max, c))
    # zero-strain screening value, Eq. origin: N3(1) = 1 + sum_i 2 gamma_i (V-U)(V-W)
    n3 = []
    for long_ in (True, False):
        t = (0. if long_ else np.pi / 2) - np.radians(phi)
        U, Vv = A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2
        n3.append(1 + NFAM * 2 * (k1 / mu) * (Vv - U) * (Vv - W))
    V[f"sv-{s}-NthreeOz"], V[f"sv-{s}-NthreeOth"] = tv.fmt(n3[0], 2), tv.fmt(n3[1], 2)
# The annulus fibrosus is a tissue whose transverse response has been MEASURED auxetic
# (lamellar plane), so an auxetic verdict there is no artifact.  It stays in the table
# and in the map, and the counts of artifacts below are taken over the other sets.
MEASURED_AUXETIC = {"Annulus fibrosus"}
assert MEASURED_AUXETIC <= {r[0] for r in rows}
art = [r for r in rows if r[0] not in MEASURED_AUXETIC]
art_aux = [r for r in art if r[6]]
at_origin = [r for r in art if any(c is not None and c < 1.005 for c in r[4:6])]
nonaux = [r for r in rows if not r[6]]
w0a = [r for r in art if r[3] < 1e-9]
k2s = sorted((k2 for (_, _, _, _, _, k2, _, _, _) in SETS), reverse=True)
k2s = sorted(set(k2s), reverse=True)
V.update({
    "sv-nsets": len(rows), "sv-nsets-word": tv.word(len(rows)),
    "sv-nart": len(art), "sv-nart-word": tv.word(len(art)),
    "sv-naux": len(art_aux), "sv-naux-word": tv.word(len(art_aux)),
    "sv-nnonaux-word": tv.word(len(nonaux)),
    "sv-nWzero": len(w0a), "sv-nWzero-word": tv.word(len(w0a)),
    "sv-nWpos": len(wpos), "sv-nWpos-word": tv.word(len(wpos)),
    "sv-flips": flips,
    "sv-norigin": len(at_origin), "sv-norigin-word": tv.word(len(at_origin)),
    "sv-minW-nonaux": tv.fmt(min(r[3] for r in nonaux), 3),
    "sv-ktwo-max": f"{k2s[0]:.1f}", "sv-ktwo-second": f"{k2s[1]:.0f}",
    "sv-ktwo-ratio": f"{k2s[0] / k2s[1]:.0f}",
    "sv-ktwo-ratio-word": tv.word(int(round(k2s[0] / k2s[1]))),
    "sv-nsrc-word": tv.word(len({r[1] for r in rows})),
    "sv-nsrc-art-word": tv.word(len({r[1] for r in art})),
    "sv-nWzero-model-word": tv.word(sum(1 for r in w0a if r[2] == 'HGO')),
    "sv-nWzero-kappa-word": tv.word(sum(1 for r in w0a if r[2] != 'HGO')),
    "sv-naux-Wsmall-word": tv.word(sum(1 for r in art_aux if r[3] < 0.05)),
    "sv-Wsmall-max": tv.fmt(max(r[3] for r in art_aux if r[3] < 0.05), 3),
    "sv-minW-nonaux-floor": f"{np.floor(100 * min(r[3] for r in nonaux)) / 100:.2f}",
    "sv-nnonaux-minus-one-word": tv.word(len(nonaux) - 1),
})

# Footnotes of Table survey: the non-auxetic sets beyond the reported range.  One set
# turns auxetic after its range; the others hold up to L1_TOP.  The control set of
# Laubrie et al. is assessed before damage and also reported to the end of the test.
L1_TOP, L1_CTL = 3.0, 1.9


def onset_to(row, top):
    name, src, model, mu, k1, k2, kw, phi, l1max = row
    A, B, C = ABC(model, **kw)
    out = []
    for long_ in (True, False):
        t = (0. if long_ else np.pi / 2) - np.radians(phi)
        out.append(crit(A + B * np.cos(t) ** 2, A + B * np.sin(t) ** 2, A + C, k1 / mu, k2, top))
    return min((c for c in out if c is not None), default=None)


_non = {r[0] for r in nonaux}
_late = {s[0]: onset_to(s, L1_TOP) for s in SETS if s[0] in _non}
_turn = [n for n, c in _late.items() if c is not None]
assert len(_turn) == 1, _turn
print(f"non-auxetic sets beyond the range: {_turn[0]} auxetic from {_late[_turn[0]]:.3f}")
_ctl = [s for s in SETS if s[0] in _non and s[8] == 1.5 and "CTL" in s[0]]
assert len(_ctl) == 1 and onset_to(_ctl[0], L1_CTL) is None
V["sv-late-onset"] = tv.fmt(_late[_turn[0]], 2)
V["sv-late-top"] = tv.fmt(L1_TOP, 0)
V["sv-ctl-top"] = tv.fmt(L1_CTL, 1)
tv.emit("survey", V)
