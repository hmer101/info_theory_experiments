from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve
from scipy.linalg import solve_triangular

from info_theory.inference.gp import OutlineUpdate, factor, noise
from info_theory.observations.surveys import Survey


@dataclass(frozen=True)
class Score:
    eig: float
    mse: float
    mc_se: float = 0.
    predicted_rmse_gain: float | None = None
    rmse_predictive_low: float | None = None
    rmse_predictive_high: float | None = None
    rmse_mc_se: float | None = None
    plume_eig: float | None = None
    plume_mse: float | None = None


def target_factor(matrix, jitter):
    adjusted = matrix.copy()
    adjusted.flat[::len(matrix) + 1] += jitter
    return np.tril(factor(adjusted)[0])


def factor_logdet(lower):
    return 2 * np.log(np.diag(lower)).sum()


def logdet(matrix, jitter):
    return factor_logdet(target_factor(matrix, jitter))


def rmse_draws(before_error, after_error):
    return np.sqrt(np.mean(before_error**2, axis=0)) - np.sqrt(np.mean(after_error**2, axis=0))


def forecast_summary(gains):
    lo, hi = np.quantile(gains, [0.025, 0.975])
    return float(np.mean(gains)), float(lo), float(hi), float(np.std(gains, ddof=1) / np.sqrt(len(gains)))


class Scorer:
    def __init__(self, target_xyz, settings, plume=None):
        self.target = (Survey('EIG target', target_xyz, 0.),)
        self.settings = settings
        self.jitter = settings.target_jitter_fraction * settings.prior_configured_signal_sd**2
        self.plume = np.flatnonzero(plume) if plume is not None and np.any(plume) else None

    def plume_reduction(self, before, cross, before_logdet):
        regional_cross = cross[:, self.plume]
        after = before - regional_cross.T @ regional_cross
        return (.5 * (before_logdet - logdet(after, self.jitter)),
                float(np.sum(regional_cross**2) / len(self.plume)))


    def diagnostics(self, belief, truth):
        mean = belief.mean(self.target)
        covariance = belief.cov(self.target, self.target)
        lower = target_factor(covariance, self.jitter)
        error = truth - mean
        z = solve_triangular(lower, error, lower=True, check_finite=False)
        variance = np.diag(covariance)
        mse = float(np.mean(error**2))
        mpv = float(variance.mean())
        covariance_mse_sd = float(np.sqrt(2 * np.sum(covariance**2)) / len(z))
        coverage = float(np.mean(abs(error) <= 1.96 * np.sqrt(np.maximum(variance, 0))))
        constant = len(z) * np.log(2 * np.pi) + factor_logdet(lower)
        result = dict(target_mse=mse, mean_posterior_variance=mpv,
                    mse_calibration_ratio=mse / mpv if mpv > 0 else None,
                    model_mse_sd=covariance_mse_sd, target_interval_coverage=coverage,
                    joint_log_density=float(-0.5 * (constant + z @ z)), entropy=float(0.5 * (constant + len(z))),
                    mean=mean, sd=np.sqrt(np.maximum(variance, 0)))
        if self.plume is not None:
            regional = target_factor(covariance[np.ix_(self.plume, self.plume)], self.jitter)
            residual = solve_triangular(regional, error[self.plume], lower=True, check_finite=False)
            result.update(plume_target_mse=float(np.mean(error[self.plume]**2)),
                          plume_variance=float(variance[self.plume].mean()),
                          plume_density=float(-.5 * (len(self.plume) * np.log(2 * np.pi)
                                                     + factor_logdet(regional) + residual @ residual)))
        return result

    def reduction(self, belief, designs, variances, rng):
        covariance = belief.cov(designs, designs)
        covariance.flat[::len(covariance) + 1] += variances
        lower = factor(covariance)[0]
        cross = solve_triangular(lower, belief.cov(designs, self.target), lower=True, check_finite=False)
        before = belief.cov(self.target, self.target)
        after = target_factor(before - cross.T @ cross, self.jitter)
        eig = 0.5 * (logdet(before, self.jitter) - factor_logdet(after))
        count = self.settings.rmse_predictive_draw_count
        error = after @ rng.standard_normal((len(before), count))
        shift = cross.T @ rng.standard_normal((len(cross), count))
        plume = {}
        if self.plume is not None:
            regional = before[np.ix_(self.plume, self.plume)]
            plume['plume_eig'], plume['plume_mse'] = self.plume_reduction(
                regional, cross, logdet(regional, self.jitter))
        return Score(float(eig), float(np.sum(cross**2) / cross.shape[1]), 0.,
                     *forecast_summary(rmse_draws(error + shift, error)), **plume)

    def score(self, belief, designs, rng, prior=None, linear_designs=()):
        if designs[0].kind != 'outline':
            return self.reduction(belief, designs, noise(designs), rng)
        update = OutlineUpdate(belief, designs[0])
        before = belief.cov(self.target, self.target)
        log_before = logdet(before, self.jitter)
        target_cross = belief.cov(designs, self.target)
        projection = solve_triangular(update.lower, target_cross, lower=True, check_finite=False)
        conditional = target_factor(before - projection.T @ projection, self.jitter)
        if prior is not None:
            reading_cov = prior.cov(linear_designs, linear_designs)
            reading_cov.flat[::len(reading_cov) + 1] += noise(linear_designs)
            lower = factor(reading_cov)[0]
            explained = solve_triangular(lower, prior.cov(linear_designs, self.target + designs),
                                         lower=True, check_finite=False)
            prior_mean = prior.mean(designs)
        outcomes, rmse, plume_outcomes = [], [], []
        if self.plume is not None:
            regional = before[np.ix_(self.plume, self.plume)]
            regional_logdet = logdet(regional, self.jitter)
        for _ in range(self.settings.outline_predictive_draw_count):
            shift = 0.
            if prior is not None:
                innovation = explained.T @ rng.standard_normal(len(explained))
                shift, mask_shift = np.split(innovation, [len(before)])
                update.mean = prior_mean + mask_shift
            latent = rng.standard_normal(len(update.mean))
            values = (update.mean + update.lower @ latent
                      + update.survey.sd * rng.standard_normal(len(latent))) >= 0
            pseudo, variance = update.sites(values)
            cov = update.cov.copy()
            cov.flat[::len(cov) + 1] += variance
            lower = factor(cov)[0]
            target = solve_triangular(lower, target_cross, lower=True, check_finite=False)
            eig = 0.5 * (log_before - logdet(before - target.T @ target, self.jitter))
            outcomes.append((eig, np.sum(target**2) / target.shape[1]))
            if self.plume is not None:
                plume_outcomes.append(self.plume_reduction(regional, target, regional_logdet))
            correction = target.T @ solve_triangular(lower, pseudo - update.mean, lower=True,
                                                      check_finite=False)
            residual = projection.T @ latent + conditional @ rng.standard_normal(len(before))
            rmse.append(rmse_draws(residual + shift, residual - correction))
        eig, mse = np.mean(outcomes, axis=0)
        plume = dict(zip(('plume_eig', 'plume_mse'), map(float, np.mean(plume_outcomes, axis=0)))) if plume_outcomes else {}
        return Score(float(eig), float(mse), float(np.std(np.array(outcomes)[:, 0], ddof=1)
                                                 / np.sqrt(len(outcomes))), *forecast_summary(rmse), **plume)


def linear_models(prior, designs, target, selections, jitter):
    target_cov = prior.cross((target,), (target,))
    before = target_factor(target_cov, jitter)
    models = []
    for indices in selections:
        selected = tuple(designs[i] for i in indices)
        covariance = prior.cross(selected, selected)
        covariance.flat[::len(covariance) + 1] += noise(selected)
        cross = prior.cross(selected, (target,))
        gain = cho_solve((target_factor(covariance, 0), True), cross).T
        posterior = target_cov - gain @ cross
        lower = target_factor(posterior, jitter)
        models.append((gain, lower, np.diag(posterior), 0.5 * (factor_logdet(before) - factor_logdet(lower))))
    return before, models
