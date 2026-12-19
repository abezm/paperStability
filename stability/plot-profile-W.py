"""Figure: the profile likelihood of W, and why the axial data cannot arbitrate.

The axial residual is nearly flat along W, so the axial data alone do not decide whether a
calibrated set is auxetic.

The curve is the profile SSE(W): W is held on a grid and every other parameter is
re-optimized freely.  The shaded strip runs to the last auxetic grid point; the boundary
lies between that point and the next one.  The star is the unconstrained GHO optimum of
bic-ladder.py, which lies on the profile.  The point of the figure is
the vertical scale: R^2 varies in the fourth decimal across the whole range.

Numbers produced by stability/profile-W.py, run twice: once with k2 free (it collapses to
the lower bound, because the data over lambda_1 <= 1.5 do not ask for exponential
stiffening), and once with k2 held away from that degenerate corner.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

# W, R2, NRMSE[%], onset (None if non-auxetic)   -- from profile-W.py, k2 free
FREE = [
    (0.00, 0.9964, 1.53, 1.11), (0.03, 0.9965, 1.50, 1.12), (0.06, 0.9967, 1.47, 1.13),
    (0.09, 0.9968, 1.44, 1.15), (0.12, 0.9969, 1.41, 1.17), (0.15, 0.9970, 1.39, 1.23),
    (0.18, 0.9970, 1.38, None), (0.21, 0.9970, 1.38, None), (0.24, 0.9970, 1.40, None),
    (0.27, 0.9969, 1.43, None), (0.30, 0.9966, 1.48, None), (0.33, 0.9963, 1.56, None),
    (0.36, 0.9956, 1.69, None), (0.39, 0.9945, 1.90, None),
]

# profile-W.py stores its rows; when the store exists it replaces the table above.
import json
_free = os.path.join(_HERE, "profile-W-k2floor-0.01.json")
if os.path.exists(_free):
    FREE = [(d['W'], d['r2'], d['nrmse'], d['onset']) for d in json.load(open(_free))]
_held = os.path.join(_HERE, "profile-W-k2floor-1.json")
HELD = json.load(open(_held)) if os.path.exists(_held) else None

PUBLISHED = (0.285, 0.9842, 3.20)      # Laubrie et al. (2023), control, GHO
import sys
sys.path.insert(0, _HERE)
import texvals as tv
LD = tv.read('bic-ladder')
OPT = (float(LD['ld-laubrie-GHO-W']), float(LD['ld-laubrie-GHO-Rtwo']),
       float(LD['ld-laubrie-GHO-nrmse']))     # unconstrained GHO optimum (Table ladder)

w   = np.array([r[0] for r in FREE])
r2  = np.array([r[1] for r in FREE])
nr  = np.array([r[2] for r in FREE])
aux = np.array([r[3] is not None for r in FREE])
i_last_aux = int(np.flatnonzero(aux).max())
W_AUX_MAX = w[i_last_aux]               # last auxetic grid point
assert not aux[i_last_aux + 1:].any()   # one boundary on the grid
# W = 0 is the HGO optimum of Table ladder: the figure and the table give one onset
assert LD['ld-laubrie-HGO-verdict'] == f"auxetic at {tv.fmt(FREE[0][3], 2)}"

fig, ax = plt.subplots(figsize=(fs.width(0.82), 3.2))

ax.axvspan(0.0, W_AUX_MAX, color='#d62728', alpha=0.08, zorder=0)
ax.text(W_AUX_MAX / 2, 3.10, 'auxetic region', ha='center', va='top',
        fontsize=fs.FONT, color='#a01515')

ax.plot(w, nr, '-', color='0.35', lw=fs.LW, zorder=3)
ax.plot(w[aux],  nr[aux],  'o', ms=6, mfc='#d62728', mec='w', mew=fs.LW_AUX, zorder=4,
        clip_on=False, label='auxetic optimum')
ax.plot(w[~aux], nr[~aux], 'o', ms=6, mfc='none', mec='0.35', mew=fs.LW, zorder=4,
        label='non-auxetic optimum')

# the unconstrained optimum, and the auxetic corner
i_best = int(np.argmin(nr))
ax.plot(OPT[0], OPT[2], '*', ms=9, mfc='0.2', mec='w', mew=fs.LW_AUX, zorder=5)
ax.annotate(f'optimum:  $W$={OPT[0]:.3f},  $R^2$={OPT[1]:.4f}',
            (OPT[0], OPT[2]), xytext=(-15, 32), textcoords='offset points',
            fontsize=fs.FONT, color='0.2', ha='left',
            arrowprops=dict(arrowstyle='-', color='0.5', lw=fs.LW_AUX))
ax.annotate(f'$W$=0:  auxetic from $\\lambda_1$={FREE[0][3]:.2f},\n$R^2$={r2[0]:.4f}',
            (w[0], nr[0]), xytext=(16, 26), textcoords='offset points',
            fontsize=fs.FONT, color='#a01515',
            arrowprops=dict(arrowstyle='-', color='#d62728', lw=fs.LW_AUX))

ax.plot(PUBLISHED[0], PUBLISHED[2], 's', ms=6, mfc='#1f77b4', mec='w', mew=fs.LW_AUX, zorder=5)
ax.annotate('set published by the source:\n$W$=0.285, $R^2$=0.984',
            (PUBLISHED[0], PUBLISHED[2]),
            xytext=(-14, -20), textcoords='offset points', ha='right',
            fontsize=fs.FONT, color='#1f77b4',
            arrowprops=dict(arrowstyle='-', color='#1f77b4', lw=fs.LW_AUX))

ax.set_xlabel(r'$W=(\mathbf{H})_{33}$',
              fontsize=fs.LABEL)
ax.set_ylabel('NRMSE  [%]', fontsize=fs.LABEL)
# limits land exactly on ticks, so every corner of the frame carries one
ax.set_xlim(0.0, 0.40)
ax.set_ylim(1.25, 3.50)
ax.set_xticks(np.arange(0.0, 0.401, 0.05))
ax.set_yticks(np.arange(1.25, 3.501, 0.25))
ax.tick_params(which='both', direction='out', bottom=True, left=True,
               top=False, right=False)
ax.grid(alpha=.25)
ax.legend(loc='center right', fontsize=fs.FONT, framealpha=.95)

plt.tight_layout()
plt.savefig(os.path.join(_ROOT, 'stability/profile-W.png'), dpi=140)
plt.savefig(os.path.join(_ROOT, 'stab2-latex/figs/profile-W.pdf'))
print('wrote stability/profile-W.png and stab2-latex/figs/profile-W.pdf')
print(f'  NRMSE ranges over [{nr.min():.2f}, {nr.max():.2f}]%  '
      f'while R2 ranges over [{r2.min():.4f}, {r2.max():.4f}]')
print(f'  an auxetic fit (W=0) costs {nr[0]-nr.min():.2f} percentage points of NRMSE '
      f'against the best')

# ---- numbers quoted in the text ------------------------------------------------
# Distance of a profile point from the optimum on the scale of the BIC: at a common number
# of parameters the BIC difference is n ln(SSE / SSE_opt).  SSE_opt is the smallest SSE on
# the profile; the GHO optimum of bic-ladder.py agrees with it to the printed R2.
N_PTS = 102                             # Laubrie control, both directions, l1 <= 1.5 (noise-check.py)
assert abs(float(tv.read('noise-check').get('nc-laubrie-n', N_PTS)) - N_PTS) < .5


def auxbest(rows):
    best = min(rows, key=lambda d: d['sse'])
    a = min((d for d in rows if d['onset'] is not None), key=lambda d: d['sse'])
    return best, a, N_PTS * np.log(a['sse'] / best['sse'])


FJ = json.load(open(_free))
b_f, a_f, dbic_f = auxbest(FJ)
dbic_zero = N_PTS * np.log(FJ[0]['sse'] / b_f['sse'])
d_r2 = b_f['r2'] - a_f['r2']
e = int(np.floor(np.log10(d_r2)))
tv.emit('plot-profile-W', {
    'pf-Wzero-Rtwo': tv.fmt(r2[0], 4),
    'pf-Wzero-onset': tv.fmt(FREE[0][3], 2),
    'pf-opt-Rtwo': tv.fmt(r2[i_best], 4),
    'pf-Wend': tv.fmt(w[-1], 2),
    'pf-Wstep': tv.fmt(w[1] - w[0], 2),
    'pf-Rtwo-min': tv.fmt(r2.min(), 4),
    'pf-Waux-lastgrid': tv.fmt(w[i_last_aux], 2),
    'pf-Wnonaux-firstgrid': tv.fmt(w[i_last_aux + 1], 2),
    'pf-auxbest-W': tv.fmt(a_f['W'], 2),
    'pf-auxbest-onset': tv.fmt(a_f['onset'], 2),
    'pf-auxbest-dRtwo': f"{d_r2 / 10 ** e:.0f}\\times10^{{{e}}}",
    'pf-auxbest-dbic': tv.fmt(dbic_f, 1),
    'pf-auxbest-drmse': tv.fmt(np.sqrt(a_f['sse'] / N_PTS) - np.sqrt(b_f['sse'] / N_PTS), 3),
    'pf-Wzero-dbic': tv.fmt(dbic_zero, 0),
    'pf-dRtwo-range': tv.fmt(float(tv.fmt(r2.max(), 4)) - float(tv.fmt(r2.min(), 4)), 4),
    'pf-pub-W': tv.fmt(PUBLISHED[0], 3),
    'pf-pub-Rtwo': tv.fmt(PUBLISHED[1], 3),
    **({} if HELD is None else {
        'pf-held-Rtwo-min': tv.fmt(min(d['r2'] for d in HELD), 4),
        'pf-held-Rtwo-max': tv.fmt(max(d['r2'] for d in HELD), 4),
        'pf-held-auxbest-W': tv.fmt(auxbest(HELD)[1]['W'], 2),
        'pf-held-auxbest-dbic': tv.fmt(auxbest(HELD)[2], 0),
        'pf-held-ktwo-floor': tv.fmt(1.0, 1),
        'pf-held-best-W': tv.fmt(auxbest(HELD)[0]['W'], 2),
        'pf-held-rmse-best': tv.fmt(np.sqrt(auxbest(HELD)[0]['sse'] / N_PTS), 2),
        'pf-held-rmse-aux': tv.fmt(np.sqrt(auxbest(HELD)[1]['sse'] / N_PTS), 2),
    }),
})
