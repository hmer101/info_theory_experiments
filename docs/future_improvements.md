# Future improvements (info_theory)

## Ensemble covariance shrinkage

**Status:** implemented as `Settings.prior_ensemble_shrinkage` (default 0, off). It affects only `gp_prior='ensemble'`
(the full ensemble prior), not the squared-exponential tabs (`ensemble_hyperparameters`, `configured`, `d0_fit`).

**Problem.** The full ensemble prior uses the sample covariance of N simulated fields (N = 400). That estimate is
noisy, and it has rank at most N - 1, so any spatial pattern the N fields happen not to contain gets zero prior
variance. After conditioning on data, the remaining uncertainty sits mostly in those badly estimated directions,
so the posterior is too confident. On multi_peak, d0 = 16: MSE / predicted variance 1.29 without d0, 1.35 with it.

**Idea.** Blend the ensemble covariance S with a smooth, full-rank target T:

    C = (1 - a) S + a T,    T = D R D

D is the ensemble's pointwise SD field, so pointwise variances are unchanged. R is a squared-exponential correlation
with the ensemble's fitted length scales. T has no missing directions, so C has none either, while keeping most
of the learned plume structure. In code (`priors.make_prior`) this is done without forming dense matrices: the
ensemble residuals are scaled by sqrt(1 - a), and an SE term with SD field sqrt(a) D is added.

**Choosing a.** Choose by held-out log density of fresh simulator fields that are neither the prior's ensemble nor
the scored truths. On 200 fresh fields (`2_test_results/calibration_controls_2026-12-06/controls_report.json`),
log density was 381, 770, 820, 846, 848, 832 and 797 nats for a = 0, .05, .1, .2, .3, .5 and .7, so a = 0.3.

**Evidence** (`2_test_results/calibration_controls_2026-12-06/results.md`):
- a = 0.3 gives MSE / predicted variance 1.17 / 1.15 (from 1.29 / 1.35), with an EIG slope of 0.96.
- About 0.17 of the original overconfidence is ensemble sampling error, which shrinkage can fix.
- About 0.15 comes from non-Gaussian simulator truths, which shrinkage cannot fix.

**To do before making it the default:**
- Select a automatically in `run.py` and `paired_cohort.py` from a held-out batch (for example 200 extra fields
  with a separate seed), not as a fixed number.
- Try Ledoit-Wolf / Oracle Approximating Shrinkage formulas for a. They are closed-form, so they don't need a held-out
  batch.
- Try localization (a Schur product of S with a compact taper) as an alternative or complement. It removes spurious
  long-range correlations, which shrinkage only damps.
- Re-check on mismatched ensembles (the 'broad' ensemble test). Shrinkage may help most there.
