"""Investigate why sensor-benefit forecasts are miscalibrated on simulator plumes.

Each variant pairs a GP prior (mean function and covariance) with an optional initial survey d0
and optional refitting. Forecasts and realized outcomes use the same Scorer as the cohort runner,
so differences come only from the prior. Results are pooled per action across held-out fields.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from info_theory.evaluation.scores import Scorer, factor_logdet, target_factor
from info_theory.fields.truth import interpolate, targets
from info_theory.inference.gp import Belief, Prior, fit
from info_theory.inference.priors import kernel, with_kernel
from info_theory.observations.simulate import boundary_covariance, observe
from info_theory.observations.surveys import Readings, Survey, boats, camera, pilot_sites
from info_theory.result_io import load_npz
from info_theory.settings import Settings
from info_theory.studies.followup import FollowupSettings
from info_theory.studies.settings import overrides


class MomentPrior(Prior):
    """SE correlation scaled by a constant or spatial SD field, plus a mean and optional ensemble term.

    k(x, x') = s(x) s(x') rho(x - x') + phi(x) phi(x')^T, where s is the SE signal SD or an SD field and
    phi are training-field residuals divided by sqrt(N). Camera columns are depth-weighted sums of
    point atoms at the simulator depths, so every term is integrated through the column the same way.
    """

    def __init__(self, settings, axes, constant=0., mean_field=None, residuals=None, sd_field=None,
                 floor_sd=0.):
        super().__init__(settings, axes[2])
        self.axes = axes
        self.constant = constant
        self.mean_field = mean_field
        self.residuals = residuals
        self.sd_field = sd_field
        self.floor_sd = floor_sd
        self.cache = {}

    def fields_at(self, survey, stack):
        # Evaluate fields (last axis stacks fields) at points or as projected columns.
        x, y, z = self.axes
        lookup = RegularGridInterpolator((x, y, z), stack.swapaxes(0, 1))
        if survey.kind == 'point':
            return lookup(np.clip(survey.xyz, [x[0], y[0], z[0]], [x[-1], y[-1], z[-1]]))
        xy = np.clip(survey.xyz[:, :2], [x[0], y[0]], [x[-1], y[-1]])
        points = np.column_stack((np.repeat(xy, len(z), axis=0), np.tile(z, len(xy))))
        column = np.einsum('nzk,z->nk', lookup(points).reshape(len(xy), len(z), -1), self.weights)
        return column * (self.settings.camera_brightness_gain if survey.kind == 'brightness' else 1)

    def cached(self, tag, survey, compute):
        key = (tag, survey.kind, survey.xyz.tobytes())
        if key not in self.cache:
            self.cache[key] = compute()
        return self.cache[key]

    def atoms(self, survey):
        # Point atoms, their SD and column weights (None for point surveys).
        def compute():
            if survey.kind == 'point':
                xyz, weight = survey.xyz, None
            else:
                z = self.axes[2]
                xyz = np.column_stack((np.repeat(survey.xyz[:, :2], len(z), axis=0), np.tile(z, len(survey.xyz))))
                gain = self.settings.camera_brightness_gain if survey.kind == 'brightness' else 1
                weight = self.weights * gain
            if self.sd_field is None:
                sd = np.full(len(xyz), self.settings.prior_configured_signal_sd)
            else:
                x, y, zz = self.axes
                lookup = RegularGridInterpolator((x, y, zz), self.sd_field.swapaxes(0, 1))
                sd = lookup(np.clip(xyz, [x[0], y[0], zz[0]], [x[-1], y[-1], zz[-1]]))
            return xyz, sd, weight
        return self.cached('a', survey, compute)

    def features(self, survey):
        return self.cached('f', survey, lambda: self.fields_at(survey, self.residuals)
                           / np.sqrt(self.residuals.shape[-1]))

    def correlation(self, a, b, floor=False):
        cfg = self.settings
        xyz_a, sd_a, w_a = self.atoms(a)
        xyz_b, sd_b, w_b = self.atoms(b)
        _, horizontal, vertical = kernel(cfg)
        k = cdist(xyz_a[:, :2], xyz_b[:, :2], 'sqeuclidean') * (-.5 / horizontal**2)
        k -= .5 * ((xyz_a[:, 2:] - xyz_b[:, 2:].T) / vertical)**2
        np.exp(k, out=k)
        if floor:
            k *= self.floor_sd**2
        else:
            k *= sd_a[:, None] * sd_b[None, :]
        if w_a is not None:
            k = np.einsum('nzm,z->nm', k.reshape(-1, len(w_a), k.shape[1]), w_a)
        if w_b is not None:
            k = k.reshape(k.shape[0], -1, len(w_b)) @ w_b
        return k

    def covariance(self, a, b):
        result = self.correlation(a, b)
        if self.floor_sd:
            result = result + self.correlation(a, b, floor=True)
        if self.residuals is not None:
            result = result + self.features(a) @ self.features(b).T
        if a.kind == b.kind == 'outline':
            result = result + self.settings.camera_threshold_prior_sd**2 + boundary_covariance(
                a.xyz, b.xyz, self.settings)
        return result

    def mean(self, survey):
        base = super().mean(survey)
        if survey.kind == 'point':
            column_weight = 1.
        else:
            gain = self.settings.camera_brightness_gain if survey.kind == 'brightness' else 1
            column_weight = gain * self.weights.sum()
        base = base + self.constant * column_weight
        if self.mean_field is not None:
            base = base + self.cached('m', survey, lambda: self.fields_at(survey, self.mean_field[..., None])[:, 0])
        return base


def se_nll(log_theta, xyz, values, nugget, constant_mean):
    # Pooled negative log marginal likelihood across fields for (sd, horizontal, vertical).
    sd, horizontal, vertical = np.exp(log_theta)
    total = 0.
    for points, residual in zip(xyz, values):
        d_h = cdist(points[:, :2], points[:, :2], 'sqeuclidean')
        d_z = (points[:, 2:] - points[:, 2:].T)**2
        k = sd**2 * np.exp(-.5 * d_h / horizontal**2 - .5 * d_z / vertical**2)
        k.flat[::len(k) + 1] += nugget
        try:
            factor = cho_factor(k, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        if constant_mean:
            ones = np.ones(len(residual))
            solved = cho_solve(factor, np.column_stack((residual, ones)))
            residual = residual - (ones @ solved[:, 0]) / (ones @ solved[:, 1])
        alpha = cho_solve(factor, residual)
        total += .5 * residual @ alpha + np.log(np.diag(factor[0])).sum()
    return total


def fit_se(xyz, values, nugget, constant_mean, start=(1., 8., 1.5)):
    result = minimize(se_nll, np.log(start), args=(xyz, values, nugget, constant_mean), method='L-BFGS-B',
                      bounds=[(np.log(.01), np.log(20)), (np.log(.5), np.log(80)), (np.log(.1), np.log(10))])
    return tuple(np.exp(result.x))


def training_samples(axes, fields, count, points, seed, mean_field=None):
    """Sample random grid points from training fields, returning coordinates and residual values."""
    rng = np.random.default_rng(seed)
    x, y, z = axes
    xyz, values = [], []
    for field in fields[:count]:
        iy, ix, iz = (rng.integers(0, n, points) for n in field.shape)
        residual = field if mean_field is None else field - mean_field
        xyz.append(np.column_stack((x[ix], y[iy], z[iz])))
        values.append(residual[iy, ix, iz])
    return xyz, values


@dataclass(frozen=True)
class Variant:
    name: str
    prior: str
    initial: int = 0
    refit: str = 'none'


def scaled(settings, sd, lengths):
    return with_kernel(settings, float(sd), float(lengths[0]), float(lengths[1]))


def build_prior(variant, settings, axes, library):
    kind = variant.prior
    if kind == 'current':
        return Prior(settings, axes[2]), settings
    if kind in ('zero_se', 'constant_se', 'meanfield_se'):
        sd, horizontal, vertical = library[kind][:3]
        fitted = scaled(settings, sd, (horizontal, vertical))
        constant = library['constant_se'][3] if kind == 'constant_se' else 0.
        mean = library['mean'] if kind == 'meanfield_se' else None
        return MomentPrior(fitted, axes, constant=constant, mean_field=mean), fitted
    if kind in ('constant_mm', 'constant_ns'):
        fitted = scaled(settings, library['sd_constant'], library['lengths_constant'])
        sd = library['rms_constant'] if kind == 'constant_ns' else None
        return MomentPrior(fitted, axes, constant=library['c'], sd_field=sd), fitted
    if kind in ('meanfield_mm', 'meanfield_ns'):
        fitted = scaled(settings, library['sd_meanfield'], library['lengths_meanfield'])
        sd = library['sd_field'] if kind == 'meanfield_ns' else None
        return MomentPrior(fitted, axes, mean_field=library['mean'], sd_field=sd), fitted
    if kind.startswith('empirical'):
        floor = (max(library['floor_sd'], .01) if kind in ('empirical', 'empirical_floorfit')
                 else float(kind.split('_')[1]))
        lengths = library['floor_lengths'] if kind == 'empirical_floorfit' else library['lengths_meanfield']
        fitted = scaled(settings, max(floor, 1e-3), lengths)
        prior = MomentPrior(fitted, axes, mean_field=library['mean'], residuals=library['residuals'],
                            sd_field=np.zeros_like(library['mean']), floor_sd=max(floor, 1e-3))
        return prior, fitted
    raise ValueError(kind)


def correlation_lengths(axes, residuals, sd, count=500, seed=8):
    """Least-squares SE lengths for the across-field correlation of residuals (fields on last axis)."""
    rng = np.random.default_rng(seed)
    x, y, z = axes
    iy, ix, iz = (rng.integers(0, n, count) for n in residuals.shape[:3])
    xyz = np.column_stack((x[ix], y[iy], z[iz]))
    values = residuals[iy, ix, iz]
    scale = sd[iy, ix, iz]
    empirical = values @ values.T / values.shape[1] / np.outer(scale, scale)
    d_h = cdist(xyz[:, :2], xyz[:, :2], 'sqeuclidean')
    d_z = (xyz[:, 2:] - xyz[:, 2:].T)**2

    def loss(log_lengths):
        h, v = np.exp(log_lengths)
        return np.sum((empirical - np.exp(-.5 * d_h / h**2 - .5 * d_z / v**2))**2)

    return tuple(np.exp(minimize(loss, np.log((10., 1.5)), method='Nelder-Mead').x))


def inflate_from_d0(prior, gp, axes, points, values, noise):
    """EnKF-style adaptation: scale the prior covariance by lambda and shift the mean by c (ML on d0)."""
    survey = Survey('d0', points, 0.)
    base = prior.covariance(survey, survey)
    residual = values - prior.mean(survey)
    ones = np.ones(len(values))

    def profile(log_scale):
        k = np.exp(log_scale) * base
        k.flat[::len(k) + 1] += noise
        factor_ = cho_factor(k, lower=True)
        shift = (ones @ cho_solve(factor_, residual)) / (ones @ cho_solve(factor_, ones))
        r = residual - shift
        return .5 * r @ cho_solve(factor_, r) + np.log(np.diag(factor_[0])).sum(), shift

    best = minimize(lambda v: profile(v[0])[0], [0.], method='L-BFGS-B', bounds=[(np.log(.05), np.log(400))]).x[0]
    scale, shift = float(np.exp(best)), float(profile(best)[1])
    adapted = MomentPrior(scaled(gp, kernel(gp)[0] * np.sqrt(scale), kernel(gp)[1:]),
                          axes, constant=prior.constant + shift, mean_field=prior.mean_field,
                          residuals=None if prior.residuals is None else prior.residuals * np.sqrt(scale),
                          sd_field=None if prior.sd_field is None else prior.sd_field * np.sqrt(scale),
                          floor_sd=prior.floor_sd * np.sqrt(scale))
    return adapted, adapted.settings, scale, shift


def d0_refit(prior, settings, axes, points, values, mode):
    """Refit hyperparameters from the initial readings by marginal likelihood."""
    noise = settings.measurement_noise_variance_d0
    if mode == 'zero':
        log_theta = minimize(se_nll, np.log(kernel(settings)),
                             args=([points], [values], noise, False), method='L-BFGS-B',
                             bounds=[(np.log(.03), np.log(3)), (np.log(.75), np.log(30)), (np.log(.15), np.log(5))]).x
        sd, horizontal, vertical = np.exp(log_theta)
        fitted = with_kernel(settings, sd, horizontal, vertical)
        return Prior(fitted, axes[2]), fitted
    if mode == 'constant':
        log_theta = minimize(se_nll, np.log(kernel(settings)),
                             args=([points], [values], noise, True), method='L-BFGS-B',
                             bounds=[(np.log(.03), np.log(10)), (np.log(.75), np.log(60)), (np.log(.15), np.log(8))]).x
        sd, horizontal, vertical = np.exp(log_theta)
        fitted = with_kernel(settings, sd, horizontal, vertical)
        k = Prior(fitted, axes[2]).covariance(*(Survey('d0', points, 0.),) * 2)
        k.flat[::len(k) + 1] += noise
        factor = cho_factor(k, lower=True)
        ones = np.ones(len(values))
        constant = (ones @ cho_solve(factor, values)) / (ones @ cho_solve(factor, ones))
        return MomentPrior(fitted, axes, constant=constant), fitted
    raise ValueError(mode)


def joint_terms(scorer, belief, truth):
    # Return log determinant and whitened squared residual of the target posterior.
    mean = belief.mean(scorer.target)
    lower = target_factor(belief.cov(scorer.target, scorer.target), scorer.jitter)
    z = np.linalg.solve(lower, truth - mean)
    return factor_logdet(lower), float(z @ z)


LIBRARY = {}
# Target jitter as a fraction of the prior signal variance, shared by every variant.
JITTER = 1e-9


def evaluate_field(task):
    settings, axes, field, field_index, variants, replicates, actions = task
    library = LIBRARY
    target_xyz = targets(settings)
    truth = interpolate(axes, field, target_xyz)
    surface, winch = boats(settings)
    designs = dict(S=surface, W=winch, O=camera(settings, 'outline'), B=camera(settings, 'brightness'))
    rows = []
    for variant in variants:
        try:
            rows.extend(evaluate_variant(settings, axes, field, field_index, variant, library, replicates, actions,
                                         truth, target_xyz, designs))
        except np.linalg.LinAlgError as error:
            print(f'{variant.name} field {field_index}: {error}', flush=True)
    return rows


def evaluate_variant(settings, axes, field, field_index, variant, library, replicates, actions, truth,
                     target_xyz, designs):
    rows = []
    if True:
        for replicate in range(replicates):
            prior, gp = build_prior(variant, settings, axes, library)
            seed = [settings.random_seed, field_index, replicate]
            belief = Belief(prior)
            if variant.initial:
                points = pilot_sites(settings, 'halton', variant.initial, settings.initial_point_layout_seed)
                d0 = observe(axes, field, Survey('Initial points', points, settings.d0_noise_sd), settings,
                             np.random.default_rng([*seed, 110]))
                if variant.refit == 'inflate':
                    prior, gp, scale, shift = inflate_from_d0(prior, gp, axes, points, d0.values,
                                                              settings.measurement_noise_variance_d0)
                elif variant.refit != 'none':
                    prior, gp = d0_refit(prior, settings, axes, points, d0.values, variant.refit)
                belief = fit(Belief(prior), [d0])
            scorer = Scorer(target_xyz, replace(gp, target_jitter_fraction=JITTER))
            before = scorer.diagnostics(belief, truth)
            logdet_before, q_before = joint_terms(scorer, belief, truth)
            readings = {key: observe(axes, field, design, settings, np.random.default_rng([*seed, ord(key)]))
                        for key, design in designs.items()}
            for action in actions:
                rng = np.random.default_rng([*seed, 7, *map(ord, action)])
                base = belief
                if len(action) > 1:
                    base = fit(belief, [readings[k] for k in action[:-1]])
                start = before if base is belief else scorer.diagnostics(base, truth)
                start_terms = (logdet_before, q_before) if base is belief else joint_terms(scorer, base, truth)
                score = scorer.score(base, (designs[action[-1]],), rng)
                after_belief = fit(base, [readings[action[-1]]])
                after = scorer.diagnostics(after_belief, truth)
                logdet_after, q_after = joint_terms(scorer, after_belief, truth)
                rows.append(dict(
                    variant=variant.name, field=field_index, replicate=replicate, action=action,
                    gp=list(kernel(gp)),
                    mse_before=start['target_mse'], mpv_before=start['mean_posterior_variance'],
                    predicted_mpv=start['mean_posterior_variance'] - score.mse, predicted_reduction=score.mse,
                    realized_mse=after['target_mse'], realized_reduction=start['target_mse'] - after['target_mse'],
                    actual_mpv=after['mean_posterior_variance'], eig=score.eig,
                    density_gain=after['joint_log_density'] - start['joint_log_density'],
                    logdet_before=start_terms[0], logdet_after=logdet_after,
                    q_before=start_terms[1], q_after=q_after,
                    coverage=after['target_interval_coverage'], n_target=len(truth)))
    return rows


def summarize(rows):
    table = {}
    for row in rows:
        table.setdefault((row['variant'], row['action']), []).append(row)
    lines = [f"{'variant':28s} {'act':4s} {'MSE/MPV':>8s} {'pred dMSE':>9s} {'real dMSE':>9s} "
             f"{'EIG':>8s} {'LDgain':>8s} {'dQ/2':>8s} {'cov':>5s} {'prior MSE/MPV':>13s}"]
    summary = {}
    for (variant, action), group in table.items():
        mean = {key: float(np.mean([r[key] for r in group])) for key in group[0]
                if isinstance(group[0][key], float)}
        half_q = np.mean([(r['q_before'] - r['q_after']) / 2 for r in group])
        summary[f'{variant}|{action}'] = dict(mean, half_q_drop=float(half_q), count=len(group))
        lines.append(f"{variant:28s} {action:4s} {mean['realized_mse'] / mean['predicted_mpv']:8.3f} "
                     f"{mean['predicted_reduction']:9.4f} {mean['realized_reduction']:9.4f} {mean['eig']:8.1f} "
                     f"{mean['density_gain']:8.1f} {half_q:8.1f} {mean['coverage']:5.2f} "
                     f"{mean['mse_before'] / mean['mpv_before']:13.3f}")
    return '\n'.join(lines), summary


VARIANTS = {
    'current': Variant('current', 'current'),
    'current_d0': Variant('current_d0', 'current', 64),
    'zero_se': Variant('zero_se', 'zero_se'),
    'zero_se_d0': Variant('zero_se_d0', 'zero_se', 64),
    'constant_se': Variant('constant_se', 'constant_se'),
    'constant_se_d0': Variant('constant_se_d0', 'constant_se', 64),
    'meanfield_se': Variant('meanfield_se', 'meanfield_se'),
    'meanfield_se_d0': Variant('meanfield_se_d0', 'meanfield_se', 64),
    'constant_mm': Variant('constant_mm', 'constant_mm'),
    'constant_mm_d0': Variant('constant_mm_d0', 'constant_mm', 64),
    'constant_ns': Variant('constant_ns', 'constant_ns'),
    'constant_ns_d0': Variant('constant_ns_d0', 'constant_ns', 64),
    'meanfield_mm': Variant('meanfield_mm', 'meanfield_mm'),
    'meanfield_mm_d0': Variant('meanfield_mm_d0', 'meanfield_mm', 64),
    'meanfield_ns': Variant('meanfield_ns', 'meanfield_ns'),
    'meanfield_ns_d0': Variant('meanfield_ns_d0', 'meanfield_ns', 64),
    'empirical': Variant('empirical', 'empirical'),
    'empirical_d0': Variant('empirical_d0', 'empirical', 64),
    'empirical_0.05': Variant('empirical_0.05', 'empirical_0.05'),
    'empirical_0.05_d0': Variant('empirical_0.05_d0', 'empirical_0.05', 64),
    'empirical_0.01': Variant('empirical_0.01', 'empirical_0.01'),
    'empirical_0.01_d0': Variant('empirical_0.01_d0', 'empirical_0.01', 64),
    'current_d0_refit': Variant('current_d0_refit', 'current', 64, 'zero'),
    'current_d16_refit': Variant('current_d16_refit', 'current', 16, 'zero'),
    'current_d160_refit': Variant('current_d160_refit', 'current', 160, 'zero'),
    'current_d16': Variant('current_d16', 'current', 16),
    'empirical_floorfit': Variant('empirical_floorfit', 'empirical_floorfit'),
    'empirical_d0_inflate': Variant('empirical_d0_inflate', 'empirical', 64, 'inflate'),
    'empirical_d16_inflate': Variant('empirical_d16_inflate', 'empirical', 16, 'inflate'),
    'meanfield_ns_d0_inflate': Variant('meanfield_ns_d0_inflate', 'meanfield_ns', 64, 'inflate'),
    'empirical_floorfit_d0': Variant('empirical_floorfit_d0', 'empirical_floorfit', 64),
    'current_d160': Variant('current_d160', 'current', 160),
    'empirical_d16': Variant('empirical_d16', 'empirical', 16),
    'empirical_d160': Variant('empirical_d160', 'empirical', 160),
    'meanfield_ns_d16': Variant('meanfield_ns_d16', 'meanfield_ns', 16),
    'current_d0_refit_const': Variant('current_d0_refit_const', 'current', 64, 'constant'),
}


def learn_library(axes, training, settings, nugget=1e-4, count=60, points=250, ml=True):
    """Estimate population moments, stationary fits and an ensemble floor from training fields."""
    started = time.monotonic()
    mean = training.mean(axis=0)
    variance = training.var(axis=0)
    c = float(training.mean())
    library = dict(mean=mean, c=c, sd_field=np.sqrt(variance),
                   rms_constant=np.sqrt(variance + (mean - c)**2))
    library['sd_meanfield'] = float(np.sqrt(variance.mean()))
    library['sd_constant'] = float(np.sqrt(np.mean(library['rms_constant']**2)))
    about_mean = np.moveaxis(training - mean, 0, -1)
    about_c = np.moveaxis(training - c, 0, -1)
    library['lengths_meanfield'] = correlation_lengths(axes, about_mean, library['sd_field'])
    library['lengths_constant'] = correlation_lengths(axes, about_c, library['rms_constant'])
    library['residuals'] = about_mean
    # Ensemble floor: RMS of half the training residuals outside the span of the other half.
    half = about_mean.shape[-1] // 2
    basis, _ = np.linalg.qr(about_mean[..., :half].reshape(-1, half))
    held = about_mean[..., half:].reshape(-1, about_mean.shape[-1] - half)
    outside = held - basis @ (basis.T @ held)
    library['floor_sd'] = float(np.sqrt(np.mean(outside**2)))
    outside = outside.reshape(*about_mean.shape[:3], -1)
    outside_sd = np.sqrt(np.mean(outside**2, axis=-1)) + 1e-12
    library['floor_lengths'] = correlation_lengths(axes, outside, outside_sd)
    if ml:
        xyz, raw = training_samples(axes, training, count, points, 5)
        library['zero_se'] = fit_se(xyz, raw, nugget, False)
        constant_fit = fit_se(xyz, raw, nugget, True)
        library['constant_se'] = (*constant_fit, c)
        xyz_r, residual = training_samples(axes, training, count, points, 5, mean)
        library['meanfield_se'] = fit_se(xyz_r, residual, nugget, False)
    summary = {k: v for k, v in library.items() if np.ndim(v) < 2}
    print(f'Library in {time.monotonic() - started:.0f} s: {summary}', flush=True)
    return library


def matched_outline(settings, axes, draws=300, seed=31, forecast_draws=40):
    """Draw targets and outline logits jointly from the planning GP and compare forecasts with outcomes.

    The shared threshold offset is part of the outline prior covariance, so drawing the logits from
    that covariance matches the inference model exactly. Only the Laplace update and the Monte Carlo
    forecast are approximations, which this control isolates.
    """
    rng = np.random.default_rng(seed)
    surface, winch = boats(settings)
    outline = camera(settings, 'outline')
    rows = []
    for label, base_readings in (('prior', ()), ('after surface', (surface,))):
        prior = Belief(Prior(settings, axes[2]))
        scorer = Scorer(targets(settings), replace(settings, outline_predictive_draw_count=64))
        joint = (*scorer.target, *base_readings, outline)
        cov = prior.cov(joint, joint)
        sizes = np.cumsum([len(d.xyz) for d in joint])[:-1]
        cov.flat[::len(cov) + 1] += 1e-9 + np.concatenate([np.full(len(d.xyz), d.sd**2 if d.kind == 'point' else 0.)
                                                           for d in joint]) * (np.arange(len(cov)) >= sizes[0])
        lower = np.linalg.cholesky(cov)
        mean = prior.mean(joint)
        forecast = None
        for draw in range(draws):
            sample = mean + lower @ rng.standard_normal(len(mean))
            parts = np.split(sample, sizes)
            truth, logits = parts[0], parts[-1]
            belief = prior
            if base_readings:
                belief = fit(prior, [Readings(base_readings[0], parts[1])])
            # Forecasts after the surface vary with its readings; average them over a subset of draws.
            if forecast is None or (base_readings and draw < forecast_draws):
                forecast = scorer.score(belief, (outline,), rng)
            mask = logits + outline.sd * rng.standard_normal(len(logits)) >= 0
            before = scorer.diagnostics(belief, truth)
            after = scorer.diagnostics(fit(belief, [Readings(outline, mask)]), truth)
            rows.append(dict(baseline=label, eig=forecast.eig, predicted_reduction=forecast.mse,
                             scored=bool(draw < forecast_draws or not base_readings),
                             realized_reduction=before['target_mse'] - after['target_mse'],
                             density_gain=after['joint_log_density'] - before['joint_log_density'],
                             positive_fraction=float(mask.mean())))
    for label in ('prior', 'after surface'):
        group = [r for r in rows if r['baseline'] == label]
        scored = [r for r in group if r['scored']]
        stat = {k: (float(np.mean([r[k] for r in (scored if k in ('eig', 'predicted_reduction') else group)])),
                    float(np.std([r[k] for r in group], ddof=1) / np.sqrt(len(group))))
                for k in group[0] if k not in ('baseline', 'scored')}
        print(label, json.dumps({k: [round(v, 4) for v in pair] for k, pair in stat.items()}), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation', type=Path)
    parser.add_argument('training', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--variants', nargs='+', default=['current', 'current_d0_refit'])
    parser.add_argument('--actions', nargs='+', default=['S', 'W', 'B', 'O'])
    parser.add_argument('--fields', type=int, default=48)
    parser.add_argument('--replicates', type=int, default=2)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--training-count', type=int, default=400)
    parser.add_argument('--full-resolution', action='store_true')
    parser.add_argument('--matched-outline', action='store_true')
    parser.add_argument('--approximation', default=Settings().outline_approximation)
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    settings = replace(Settings(), outline_approximation=args.approximation)
    if not args.full_resolution:
        reduced = FollowupSettings()
        settings = replace(settings, surface_sample_spacing_m=reduced.reduced_surface_sample_spacing_m,
                           winch_depth_interval_m=reduced.reduced_winch_depth_interval_m,
                           target_grid_shape=reduced.reduced_target_grid_shape)
    settings = replace(settings, **overrides(args.set))
    with load_npz(args.validation) as data:
        axes = tuple(data[k] for k in 'xyz')
        fields = data['fields'][:args.fields]
    if args.matched_outline:
        args.output.mkdir(parents=True, exist_ok=True)
        rows = matched_outline(settings, axes)
        (args.output / 'matched_outline.json').write_text(json.dumps(rows))
        return
    with load_npz(args.training) as data:
        training = data['fields'][:args.training_count]
    library = learn_library(axes, training, settings)
    variants = [VARIANTS[name] for name in args.variants]
    if not any(v.prior.startswith('empirical') for v in variants):
        library['residuals'] = None
    LIBRARY.update(library)
    tasks = [(settings, axes, field, i, variants, args.replicates, args.actions)
             for i, field in enumerate(fields)]
    started = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(evaluate_field, tasks):
            rows.extend(result)
    args.output.mkdir(parents=True, exist_ok=True)
    text, summary = summarize(rows)
    print(text)
    print(f'Evaluated in {time.monotonic() - started:.0f} s')
    stem = (args.tag + '_' if args.tag else '') + '_'.join(args.variants)[:80]
    (args.output / f'{stem}_rows.json').write_text(json.dumps(rows))
    (args.output / f'{stem}_summary.txt').write_text(text + '\n')
    (args.output / f'{stem}_library.json').write_text(json.dumps(
        {k: v for k, v in library.items() if np.ndim(v) < 2}, default=float))


if __name__ == '__main__':
    main()
