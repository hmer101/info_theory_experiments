import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import log_ndtr

from info_theory.observations.simulate import boundary_covariance, weights
from info_theory.observations.surveys import Readings, Survey


def factor(matrix):
    return cho_factor((matrix + matrix.T) * 0.5, lower=True, check_finite=False)


class Prior:
    def __init__(self, settings, depths):
        self.settings = settings
        self.depths = depths
        self.weights = weights(settings, depths)

    def covariance(self, a, b):
        cfg = self.settings
        vertical_length = cfg.prior_configured_vertical_length_scale_m
        horizontal = cdist(a.xyz[:, :2], b.xyz[:, :2], metric='sqeuclidean')
        horizontal *= -.5 / cfg.prior_configured_horizontal_length_scale_m**2
        np.exp(horizontal, out=horizontal)
        horizontal *= cfg.prior_configured_signal_sd**2
        az = a.xyz[:, 2] if a.kind == 'point' else self.depths
        bz = b.xyz[:, 2] if b.kind == 'point' else self.depths
        if a.kind == b.kind == 'point':
            for start in range(0, len(az), 256):
                rows = slice(start, start + 256)
                horizontal[rows] *= np.exp(-0.5 * ((az[rows, None] - bz) / vertical_length)**2)
            return horizontal
        vertical = np.exp(-0.5 * ((az[:, None] - bz) / vertical_length)**2)
        if a.kind != 'point':
            vertical = self.weights @ vertical
        if b.kind != 'point':
            vertical = vertical @ self.weights
        if a.kind == 'point':
            vertical = vertical[:, None]
        gain_a = cfg.camera_brightness_gain if a.kind == 'brightness' else 1
        gain_b = cfg.camera_brightness_gain if b.kind == 'brightness' else 1
        covariance = horizontal * vertical * (gain_a * gain_b)
        if a.kind == b.kind == 'outline':
            covariance += cfg.camera_threshold_prior_sd**2 + boundary_covariance(a.xyz, b.xyz, cfg)
        return covariance

    def variance(self, survey):
        return np.full(len(survey.xyz), self.settings.prior_configured_signal_sd**2)

    def mean(self, survey):
        mean = {'outline': -self.settings.camera_detection_threshold, 'brightness': self.settings.camera_brightness_offset}.get(survey.kind, 0.)
        return np.full(len(survey.xyz), float(mean))

    def cross(self, left, right):
        if len(left) == len(right) == 1:
            return self.covariance(left[0], right[0])
        return np.block([[self.covariance(a, b) for b in right] for a in left])


class Belief:
    def __init__(self, prior, parent=None, surveys=(), values=None, variance=None):
        self.prior = prior
        self.parent = parent
        self.surveys = surveys
        if surveys:
            covariance = parent.cov(surveys, surveys)
            covariance.flat[::len(covariance) + 1] += variance
            self.factor = factor(covariance)
            self.alpha = cho_solve(self.factor, values - parent.mean(surveys), check_finite=False)
        self.terms = parent.mean_terms(surveys, self.alpha) if surveys else ()

    def mean_terms(self, surveys, alpha):
        if self.parent is None:
            return [(surveys, alpha)]
        correction = self.parent.cov(self.surveys, surveys) @ alpha
        coefficient = self.alpha - cho_solve(self.factor, correction, check_finite=False)
        return self.parent.mean_terms(surveys + self.surveys, np.concatenate((alpha, coefficient)))

    def cross_solve(self, designs):
        cross = self.parent.cov(self.surveys, designs)
        return solve_triangular(self.factor[0], cross, lower=True, check_finite=False)

    def cov(self, left, right):
        if self.parent is None:
            return self.prior.cross(left, right)
        return self.parent.cov(left, right) - self.cross_solve(left).T @ self.cross_solve(right)

    def mean(self, designs):
        mean = np.concatenate([self.prior.mean(s) for s in designs])
        for surveys, coefficient in self.terms:
            mean += self.prior.cross(designs, surveys) @ coefficient
        return mean

    def grid_mean(self, axes, chunk):
        if type(self.prior) is not Prior:
            return self.generic_grid_mean(axes, chunk)
        x, y, z = axes
        xy = np.column_stack([a.ravel() for a in np.meshgrid(x, y)])
        cfg = self.prior.settings
        field = np.zeros((len(xy), len(z)))
        h = -.5 / cfg.prior_configured_horizontal_length_scale_m**2
        v = -.5 / cfg.prior_configured_vertical_length_scale_m**2
        for designs, coefficients in self.terms:
            for design in designs:
                alpha, coefficients = np.split(coefficients, [len(design.xyz)])
                stations, groups = np.unique(design.xyz[:, :2], axis=0, return_inverse=True)
                if design.kind == 'point':
                    depths, levels = np.unique(design.xyz[:, 2], return_inverse=True)
                    vertical = np.exp(v * (depths[:, None] - z)**2)
                    if len(stations) * len(depths) <= 8 * len(alpha):
                        weights = np.zeros((len(stations), len(depths)))
                        np.add.at(weights, (groups, levels), alpha)
                        depth_profiles = weights @ vertical
                    else:
                        depth_profiles = np.zeros((len(stations), len(z)))
                        np.add.at(depth_profiles, groups, alpha[:, None] * vertical[levels])
                else:
                    column = self.prior.weights @ np.exp(v * (self.prior.depths[:, None] - z)**2)
                    if design.kind == 'brightness':
                        column *= cfg.camera_brightness_gain
                    depth_profiles = np.bincount(groups, weights=alpha)[:, None] * column
                for start in range(0, len(xy), chunk):
                    rows = slice(start, start + chunk)
                    horizontal = cdist(xy[rows], stations, metric='sqeuclidean')
                    horizontal *= h
                    np.exp(horizontal, out=horizontal)
                    field[rows] += cfg.prior_configured_signal_sd**2 * (horizontal @ depth_profiles)
        return field.reshape(len(y), len(x), len(z))

    def generic_grid_mean(self, axes, chunk):
        if hasattr(self.prior, 'grid_mean'):
            field = self.prior.grid_mean(self.terms, axes, chunk)
            if field is not None:
                return field
        x, y, z = axes
        xyz = np.column_stack([a.ravel() for a in np.meshgrid(x, y, z, indexing='xy')])
        field = np.concatenate([self.mean((Survey('Grid prediction', xyz[start:start + chunk], 0.),))
                                for start in range(0, len(xyz), chunk)])
        return field.reshape(len(y), len(x), len(z))

    def diagonal(self, points):
        if self.parent is None:
            return self.prior.variance(points)
        return self.parent.diagonal(points) - np.sum(self.cross_solve((points,))**2, axis=0)


def noise(designs):
    return np.concatenate([np.full(len(s.xyz), s.sd**2) for s in designs])


def gaussian(belief, readings):
    if not readings:
        return belief
    surveys = tuple(r.survey for r in readings)
    return Belief(belief.prior, belief, surveys, np.concatenate([r.values for r in readings]), noise(surveys))


class OutlineUpdate:
    def __init__(self, belief, survey):
        self.belief = belief
        self.survey = survey
        self.mean = belief.mean((survey,))
        self.cov = belief.cov((survey,), (survey,))
        self.cov.flat[::len(self.cov) + 1] += 1e-10
        self.lower = cholesky(self.cov, lower=True)

    def sites(self, values):
        """Return Gaussian pseudo-observations and variances that approximate the probit likelihood."""
        if self.belief.prior.settings.outline_approximation == 'ep':
            return self.ep_sites(values)
        return self.laplace_sites(values)

    def ep_sites(self, values, sweeps=60, tolerance=1e-7):
        """Expectation propagation for probit sites (Rasmussen and Williams, Algorithm 3.5).

        Each site is moment matched to its tilted distribution, so the Gaussian posterior keeps the
        mean and variance of the exact one far better than Laplace when the latent prior is broad.
        """
        sign = 2 * np.asarray(values, dtype=float) - 1
        n = len(sign)
        noise_var = self.survey.sd**2
        prior_precision_mean = cho_solve((self.lower, True), self.mean, check_finite=False)
        tau, nu = np.zeros(n), np.zeros(n)
        sigma = self.cov.copy()
        mu = self.mean.copy()
        for _ in range(sweeps):
            previous = tau.copy()
            for i in range(n):
                cavity_tau = 1 / sigma[i, i] - tau[i]
                cavity_nu = mu[i] / sigma[i, i] - nu[i]
                cavity_var, cavity_mean = 1 / cavity_tau, cavity_nu / cavity_tau
                scale = np.sqrt(noise_var + cavity_var)
                z = sign[i] * cavity_mean / scale
                ratio = np.exp(-.5 * z**2 - .5 * np.log(2 * np.pi) - log_ndtr(z))
                tilted_mean = cavity_mean + sign[i] * cavity_var * ratio / scale
                tilted_var = cavity_var - cavity_var**2 * ratio * (z + ratio) / scale**2
                new_tau = max(1 / tilted_var - cavity_tau, 1e-10)
                delta = new_tau - tau[i]
                tau[i] = new_tau
                nu[i] = tilted_mean / tilted_var - cavity_nu
                column = sigma[:, i].copy()
                sigma -= (delta / (1 + delta * column[i])) * np.outer(column, column)
                mu = sigma @ (prior_precision_mean + nu)
            # Recompute the posterior from the sites to stop rank-one round-off accumulating.
            root = np.sqrt(tau)
            system = np.eye(n) + root[:, None] * self.cov * root[None, :]
            lower = cholesky(system, lower=True)
            v = solve_triangular(lower, root[:, None] * self.cov, lower=True, check_finite=False)
            sigma = self.cov - v.T @ v
            mu = sigma @ (prior_precision_mean + nu)
            if np.max(np.abs(tau - previous)) < tolerance * (1 + np.max(tau)):
                break
        return nu / tau, 1 / tau

    def laplace_sites(self, values):
        sign = 2 * np.asarray(values, dtype=float) - 1
        scaled = sign / self.survey.sd

        def terms(x):
            logits = self.mean + self.lower @ x
            t = scaled * logits
            likelihood = log_ndtr(t)
            ratio = np.exp(-0.5 * t**2 - 0.5 * np.log(2 * np.pi) - likelihood)
            return logits, t, likelihood, ratio

        def objective(x):
            _, _, likelihood, ratio = terms(x)
            return 0.5 * (x @ x) - likelihood.sum(), x - self.lower.T @ (ratio * scaled)

        result = minimize(objective, np.zeros(len(sign)), jac=True, method='L-BFGS-B',
                          options={'gtol': 1e-7, 'ftol': 1e-12, 'maxls': 60})
        if not result.success:
            raise RuntimeError(f'Outline fit failed: {result.message}')
        logits, t, _, ratio = terms(result.x)
        precision = np.maximum(1e-10, ratio * (ratio + t) * scaled**2)
        variance = 1 / precision
        return logits + variance * scaled * ratio, variance

    def apply(self, values):
        pseudo, variance = self.sites(values)
        return Belief(self.belief.prior, self.belief, (self.survey,), pseudo, variance)

    def sample(self, rng):
        return (self.mean + self.lower @ rng.standard_normal(len(self.mean))
                + self.survey.sd * rng.standard_normal(len(self.mean))) >= 0


def fit(prior, readings):
    belief = gaussian(prior, [r for r in readings if r.survey.kind != 'outline'])
    for r in readings:
        if r.survey.kind == 'outline':
            belief = OutlineUpdate(belief, r.survey).apply(r.values)
    return belief


def held_out_probe_log_density(prior, probes, seed):
    sizes = [len(reading.values) for reading in probes]
    total = sum(sizes)
    if total < 8:
        return None
    selection = np.random.default_rng(seed).permutation(total)[:144]
    held, train = np.split(selection, [min(24, len(selection) // 4)])
    training, validation = [], []
    for reading, start in zip(probes, np.cumsum([0, *sizes])):
        stop = start + len(reading.values)
        for subset, indices in ((training, train), (validation, held)):
            match = indices[(indices >= start) & (indices < stop)] - start
            if len(match):
                design = Survey(reading.survey.name, reading.survey.xyz[match], reading.survey.sd)
                subset.append(Readings(design, reading.values[match]))
    posterior = fit(prior, training)
    scores = []
    for reading in validation:
        design = reading.survey
        variance = posterior.diagonal(design) + design.sd**2
        residual = reading.values - posterior.mean((design,))
        scores.extend(-.5 * (np.log(2 * np.pi * variance) + residual**2 / variance))
    return float(np.mean(scores))


def point_blocks(xyz, chunk):
    for start in range(0, len(xyz), chunk):
        yield Survey('Prediction', xyz[start:start + chunk], 0.)
