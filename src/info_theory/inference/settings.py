from dataclasses import dataclass

from info_theory.fields.settings import PLUME_FAMILIES


# Tab label and short title for each entry of Settings.comparison_priors.
COMPARISON_PRIOR_LABELS = {
    'ensemble_hyperparameters': ('Without initial survey (ensemble hyperparameters)', 'GP Hyperparameters: Ensemble'),
    'configured': ('Without initial survey (configured hyperparameters)', 'GP Hyperparameters: Configured'),
    'd0_fit': ('With initial survey (hyperparameters fit on $d_0$; initial survey for hyperparameter tuning only)',
               'GP Hyperparameters: Fit On d0'),
    'ensemble': ('Without initial survey (full ensemble prior)', 'Full Ensemble Prior (mean field + covariance)'),
}


@dataclass(frozen=True)
class InferenceSettings:
    """Configure the GP priors and the approximation to the outline likelihood.

    Comparison priors all use the same sensor readings. The ensemble-hyperparameters
    prior uses lengths and signal variance estimated from simulator fields. The d0-fit
    prior estimates those parameters from an initial survey of the evaluated field.
    The configured prior uses fixed parameters. The full ensemble supplies both its
    mean field and covariance.
    """

    # Prior standard deviation for an unknown shared outline threshold offset.
    camera_threshold_prior_sd: float = 0.25

    # One results tab per prior. The d0-fit prior uses d0 for hyperparameter fitting only.
    comparison_priors: tuple[str, ...] = ('ensemble_hyperparameters', 'd0_fit')
    # Fitted SE priors ('ensemble_hyperparameters', 'd0_fit') also fit a constant mean. False keeps mean 0.
    prior_fit_mean: bool = False
    # Prior for single-prior tools (calibration_study, validation); the comparison uses comparison_priors.
    gp_prior: str = 'ensemble'

    # Configured prior: constant mean and marginal SD (concentration units), SE correlation lengths (m).
    prior_configured_mean: float = 0
    prior_configured_signal_sd: float = 1
    prior_configured_horizontal_length_scale_m: float = 4
    prior_configured_vertical_length_scale_m: float = 0.8
    # Bounds for the SE fits ('ensemble_hyperparameters', 'd0_fit'): (signal SD, horizontal length, vertical length).
    prior_configured_d0_fit_lower_bounds: tuple[float, float, float] = (.03, .75, .15)
    prior_configured_d0_fit_upper_bounds: tuple[float, float, float] = (3., 30., 5.)

    # Ensemble prior: simulator recipes. Keep these equal to the truth families being scored.
    prior_ensemble_families: tuple[str, ...] = PLUME_FAMILIES
    # Number of independent simulator fields in the prior ensemble.
    prior_ensemble_size: int = 400
    # Seed for the prior ensemble. It must differ from every seed used to generate scored truths.
    prior_ensemble_seed: int = 424242
    # Minimum SD of a small SE term added to the ensemble covariance, for truth outside the ensemble
    # span (sized by a split-half test) and to keep target covariances positive definite.
    prior_ensemble_floor_sd: float = 0.01
    # Shrinkage weight a: covariance = (1 - a) x ensemble + a x (ensemble SD field x SE correlation).
    # Counters finite-ensemble sampling error, which makes posteriors overconfident. 0 is the plain ensemble.
    prior_ensemble_shrinkage: float = 0.
    # Saved prior ensemble archive. Use '' to generate it; run.py saves it in the run directory.
    prior_ensemble_library: str = ''

    # Gaussian approximation to the outline probit likelihood. 'ep' is expectation propagation.
    # 'laplace' is overconfident when the prior on the column signal is broad (matched control).
    outline_approximation: str = 'ep'

    # Maximum grid points evaluated in one GP plotting batch.
    prediction_chunk_size: int = 512
