# paperStability

Code and data of the paper

> *Algebraic Criterion for Non-Auxetic Response in Uniaxial Tension of Anisotropic
> Hyperelastic Models with Exponential Fiber Stiffening*
>
> A. Bezmalinovic, C. Canales, D. Celentano and C. García-Herrera

The criterion applies to incompressible models with a generalized structure tensor and
exponential fiber stiffening (HGO, GHO and HNO). It gives the stretch at which the
response in uniaxial tension becomes auxetic, without numerical differentiation.

## Use

```bash
pip install -r requirements.txt
./reproduce.sh
```

`reproduce.sh` regenerates the numbers and figures of the paper from the stored fits and
then runs the verification suite. It exits with an error if any script fails. The numbers
are written to `stab2-latex/generated/` and the figures to `stab2-latex/figs/`. The
manuscript reads its numbers from `stab2-latex/generated/`. After a run, `git diff` shows
any difference from the paper.

## Scripts

| File | Content |
|---|---|
| `hyperbolic-reduction.py` | Closed-form transverse stretches, criterion `N2`, `N3` and critical stretch |
| `verify-paper.py` | Checks of the derivation with SymPy and with numerical solutions of the equilibrium equations |
| `stability/survey.py` | Criterion applied to the published parameter sets, without refitting |
| `stability/plot-cases.py` | Figure and tables of the study cases |
| `stability/bic-ladder.py` | Unconstrained fits of the HGO, GHO and HNO models (`GST` in the code) |
| `stability/constrained-optimum.py` | Recalibration under the non-auxetic constraint |
| `stability/constraint-cost.py` | Cost of the constraint in the axial fit |
| `stability/model-selection.py` | Fit and sensitivity of the recalibrated sets |
| `stability/profile-W-cases.py`, `profile-W.py`, `plot-profile-W.py` | Profiles of the fit against `W`, and their figure |
| `stability/fd-check.py`, `fd-survey.py` | Comparison with finite differences of the equilibrium path |
| `stability/secant-check.py` | Secant Poisson ratios |
| `stability/compressed-fiber-check.py` | Paths on which the fibers are compressed |
| `stability/global-unconstrained-fit.py`, `holz-fixed-structure.py`, `noise-check.py`, `niestrawska-W.py` | Further values quoted in the text |
| `stability/texvals.py`, `figstyle.py` | Output of the values and figure style |

## Refitting

The optima of the calibrations are stored in `stability/*.json`, and `reproduce.sh` does
not recompute them. To repeat the calibrations:

```bash
REFIT=1 python3 stability/bic-ladder.py
REFIT=1 python3 stability/global-unconstrained-fit.py
python3 stability/constrained-optimum.py
```

`profile-W-cases.py` computes only the points missing from `stability/profile-W-*.json`.
Delete those files to repeat the profiles.

## Data

- `stability/exp_data/garcia12/`: human descending thoracic aorta, three donor groups,
  digitized from García-Herrera et al. (2012).
- `stability/exp_data/holz15-new/`: adventitia of a human abdominal aorta, digitized from
  Holzapfel et al. (2015).
- `stability/exp_data/joan/`: mean curves of the control group of Laubrie et al. (2023).

The other published sets enter only through their material constants, which are listed in
`stability/survey.py` with their sources.
