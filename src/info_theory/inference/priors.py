"""GP priors learned from an independent ensemble of simulator fields.

A linear-Gaussian forecast of posterior error is calibrated on average over a population of truths
when the prior mean and covariance equal that population's first two moments, whether or not the
population is Gaussian. These priors estimate those moments from simulator fields generated with
the same recipe as the truths but an independent seed, as an ensemble Kalman filter does.
"""

from dataclasses import replace
import hashlib
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from info_theory.fields.plume_fields import generate, simulator_config
from info_theory.inference.gp import Prior
from info_theory.observations.simulate import boundary_covariance
from info_theory.observations.surveys import Survey
from info_theory.result_io import load_npz, save_npz

GP_PRIORS = ('configured', 'ensemble_hyperparameters', 'd0_fit', 'moment_matched', 'modulated', 'ensemble')
# Fields and grid nodes per field used to fit the 'ensemble_hyperparameters' prior.
ENSEMBLE_FIT_FIELDS, ENSEMBLE_FIT_POINTS = 50, 200
_LIBRARIES = {}


class FieldPrior(Prior):
    """SE correlation scaled by a constant or spatial SD field, plus a mean and optional ensemble term.

    k(x, x') = s(x) s(x') rho(x - x') + phi(x) phi(x')^T. Here s is the SE signal SD (see kernel) or an SD field, rho
    is the SE correlation with the configured length scales and phi are ensemble residuals divided
    by sqrt(N). Camera columns are depth-weighted sums of point atoms at the simulator depths, so
    every term is integrated through the water column in the same way as the truth.
    """

    def __init__(self, settings, axes, constant=0., mean_field=None, residuals=None, sd_field=None):
        super().__init__(settings, axes[2])
        self.axes = axes
        self.constant = constant
        self.mean_field = mean_field
        self.residuals = residuals
        self.sd_field = sd_field
        self.cache = {}
        self.blocks = {}

    def cached(self, tag, survey, compute):
        key = (tag, survey.kind, survey.xyz.tobytes())
        if key not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[key] = compute()
        return self.cache[key]

    def fields_at(self, survey, stack):
        # Evaluate stacked fields (fields on the last axis) at points or as projected columns.
        x, y, z = self.axes
        lookup = RegularGridInterpolator((x, y, z), stack.swapaxes(0, 1))
        if survey.kind == 'point':
            return lookup(np.clip(survey.xyz, [x[0], y[0], z[0]], [x[-1], y[-1], z[-1]]))
        xy = np.clip(survey.xyz[:, :2], [x[0], y[0]], [x[-1], y[-1]])
        points = np.column_stack((np.repeat(xy, len(z), axis=0), np.tile(z, len(xy))))
        column = np.einsum('nzk,z->nk', lookup(points).reshape(len(xy), len(z), -1), self.weights)
        return column * (self.settings.camera_brightness_gain if survey.kind == 'brightness' else 1)

    def atoms(self, survey):
        # Point atoms, the SE amplitude at each atom and column weights (None for point surveys).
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
                sd = self.fields_at(replace_kind(survey, xyz), self.sd_field[..., None])[:, 0]
            return xyz, sd, weight
        return self.cached('a', survey, compute)

    def features(self, survey):
        return self.cached('f', survey, lambda: self.fields_at(survey, self.residuals)
                           / np.sqrt(self.residuals.shape[-1]))

    def covariance(self, a, b):
        # Surveys are reused within a case, so blocks are memoized on the identity of their arrays.
        key = (id(a.xyz), a.kind, id(b.xyz), b.kind)
        hit = self.blocks.get(key)
        if hit is not None and hit[0] is a.xyz and hit[1] is b.xyz:
            return hit[2].copy()
        if len(self.blocks) > 256:
            self.blocks.clear()
        result = self.compute_covariance(a, b)
        self.blocks[key] = (a.xyz, b.xyz, result)
        # Callers add noise in place, so the cached block is never handed out directly.
        return result.copy()

    def compute_covariance(self, a, b):
        cfg = self.settings
        if self.sd_field is None:
            # Constant amplitude: the base SE prior integrates columns analytically.
            k = super().covariance(a, b)
        else:
            xyz_a, sd_a, w_a = self.atoms(a)
            xyz_b, sd_b, w_b = self.atoms(b)
            _, horizontal, vertical = kernel(cfg)
            k = cdist(xyz_a[:, :2], xyz_b[:, :2], 'sqeuclidean') * (-.5 / horizontal**2)
            k -= .5 * ((xyz_a[:, 2:] - xyz_b[:, 2:].T) / vertical)**2
            np.exp(k, out=k)
            k *= sd_a[:, None] * sd_b[None, :]
            if w_a is not None:
                k = np.einsum('nzm,z->nm', k.reshape(-1, len(w_a), k.shape[1]), w_a)
            if w_b is not None:
                k = k.reshape(k.shape[0], -1, len(w_b)) @ w_b
            if a.kind == b.kind == 'outline':
                k += cfg.camera_threshold_prior_sd**2 + boundary_covariance(a.xyz, b.xyz, cfg)
        if self.residuals is not None:
            k = k + self.features(a) @ self.features(b).T
        return k

    def grid_mean(self, terms, axes, chunk):
        """Posterior mean on the simulator grid from Belief.terms, without building grid covariances.

        The ensemble term is one product with the residual stack, which already lives on this grid.
        The SE term is separable, so each survey becomes station depth profiles that are spread
        horizontally in chunks, as in the base SE prior. Returns None if the grids differ.
        """
        if any(len(a) != len(b) or not np.allclose(a, b) for a, b in zip(axes, self.axes)):
            return None
        cfg = self.settings
        x, y, z = axes
        field = np.full((len(y), len(x), len(z)), self.constant)
        if self.mean_field is not None:
            field += self.mean_field
        ensemble = 0.
        xyz_parts, coefficient_parts = [], []
        for designs, coefficients in terms:
            for design in designs:
                alpha, coefficients = np.split(coefficients, [len(design.xyz)])
                if self.residuals is not None:
                    ensemble = ensemble + self.features(design).T @ alpha
                xyz, sd, weight = self.atoms(design)
                atom_alpha = alpha if weight is None else (alpha[:, None] * weight[None, :]).ravel()
                xyz_parts.append(xyz)
                coefficient_parts.append(atom_alpha * sd)
        if self.residuals is not None and np.ndim(ensemble):
            field += self.residuals @ ensemble / np.sqrt(self.residuals.shape[-1])
        if xyz_parts:
            xyz, coefficient = np.concatenate(xyz_parts), np.concatenate(coefficient_parts)
            stations, groups = np.unique(xyz[:, :2], axis=0, return_inverse=True)
            vertical = np.exp(-.5 * ((xyz[:, 2:] - z) / cfg.prior_configured_vertical_length_scale_m)**2)
            profiles = np.zeros((len(stations), len(z)))
            np.add.at(profiles, groups, coefficient[:, None] * vertical)
            xy = np.column_stack([a.ravel() for a in np.meshgrid(x, y)])
            spread = np.empty((len(xy), len(z)))
            for start in range(0, len(xy), chunk):
                rows = slice(start, start + chunk)
                horizontal = cdist(xy[rows], stations, 'sqeuclidean') * (-.5 / kernel(cfg)[1]**2)
                spread[rows] = np.exp(horizontal) @ profiles
            spread = spread.reshape(len(y), len(x), len(z))
            field += spread * (cfg.prior_configured_signal_sd if self.sd_field is None else self.sd_field)
        return field

    def variance(self, survey):
        if survey.kind != 'point':
            return np.diag(self.covariance(survey, survey)).copy()
        _, sd, _ = self.atoms(survey)
        result = sd**2
        if self.residuals is not None:
            result = result + np.sum(self.features(survey)**2, axis=1)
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


def replace_kind(survey, xyz):
    return replace(survey, xyz=xyz, kind='point')


def correlation_lengths(axes, residuals, sd, count=500, seed=8):
    """Least-squares SE lengths (horizontal, vertical) for the across-field correlation of residuals.

    residuals has fields on its last axis and sd is the matching pointwise SD field. Calibration
    needs the covariance across possible truths, not the spatial autocorrelation within one field.
    """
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

    return tuple(float(v) for v in np.exp(minimize(loss, np.log((10., 1.5)), method='Nelder-Mead').x))


def outside_span(axes, residuals):
    """RMS and SE lengths of what half the ensemble cannot represent in the span of the other half.

    This split-half residual is a conservative estimate of the part of a new truth that lies outside
    the ensemble span. Its correlation lengths can be much shorter than the ensemble's own, for
    example with compact peaks or thin layers, so the floor term gets its own lengths.
    """
    half = residuals.shape[-1] // 2
    basis, _ = np.linalg.qr(residuals[..., :half].reshape(-1, half))
    held = residuals[..., half:].reshape(-1, residuals.shape[-1] - half)
    outside = held - basis @ (basis.T @ held)
    rms = float(np.sqrt(np.mean(outside**2)))
    outside = outside.reshape(*residuals.shape[:3], -1)
    lengths = correlation_lengths(axes, outside, np.sqrt(np.mean(outside**2, axis=-1)) + 1e-12)
    return rms, lengths


def ensemble_key(settings):
    recipe = inspect.getsource(simulator_config).encode()
    # Tuple form, so settings reloaded from JSON (lists) give the same key.
    parts = (tuple(settings.prior_ensemble_families), settings.prior_ensemble_size, settings.prior_ensemble_seed,
             settings.domain_width_m, settings.domain_depth_m, hashlib.sha1(recipe).hexdigest()[:12])
    return '_'.join(map(str, parts))


def write_ensemble(settings, path):
    """Generate the prior ensemble with its own seed and save it with its recipe key."""
    path = Path(path)
    if path.is_file():
        with load_npz(path) as data:
            if data['key'].item() == ensemble_key(settings):
                return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f'.{path.stem}-') as folder:
        generated = Path(folder) / 'fields.npz'
        generate(settings, generated, settings.prior_ensemble_size, seed=settings.prior_ensemble_seed,
                 selected=settings.prior_ensemble_families)
        with load_npz(generated) as data:
            contents = {name: data[name] for name in data.files}
    contents['fields'] = contents['fields'].astype(np.float32)
    save_npz(path, key=ensemble_key(settings), **contents)
    return path


def library(settings, axes):
    """Load (or generate in memory) the ensemble moments used by the derived priors."""
    key = (ensemble_key(settings), settings.prior_ensemble_library)
    if key in _LIBRARIES:
        return _LIBRARIES[key]
    source = settings.prior_ensemble_library
    if source:
        with load_npz(source) as data:
            if data['key'].item() != ensemble_key(settings):
                raise ValueError(f'{source} was generated with different prior ensemble settings.')
            fields, saved_axes, seeds = data['fields'].astype(float), tuple(data[k] for k in 'xyz'), data['seeds']
    else:
        with TemporaryDirectory() as folder:
            path = write_ensemble(settings, Path(folder) / 'prior_ensemble.npz')
            with load_npz(path) as data:
                fields, saved_axes, seeds = data['fields'].astype(float), tuple(data[k] for k in 'xyz'), data['seeds']
    if any(len(a) != len(b) or not np.allclose(a, b) for a, b in zip(axes, saved_axes)):
        raise ValueError('The prior ensemble grid differs from the truth grid.')
    mean = fields.mean(axis=0)
    variance = fields.var(axis=0)
    constant = float(fields.mean())
    residuals = np.moveaxis(fields - mean, 0, -1)
    rms_about_constant = np.sqrt(variance + (mean - constant)**2)
    floor_sd, floor_lengths = outside_span(axes, residuals)
    result = dict(floor_sd=floor_sd, floor_lengths=floor_lengths,mean=mean, residuals=residuals, sd_field=np.sqrt(variance), constant=constant, seeds=seeds,
                  constant_sd=float(np.sqrt(np.mean(rms_about_constant**2))),
                  constant_lengths=correlation_lengths(axes, np.moveaxis(fields - constant, 0, -1),
                                                       rms_about_constant),
                  residual_lengths=correlation_lengths(axes, residuals, np.sqrt(variance)))
    _LIBRARIES[key] = result
    return result


def kernel(settings):
    """Return (signal SD, horizontal length, vertical length) of the SE term a prior built from settings uses."""
    return (settings.prior_configured_signal_sd, settings.prior_configured_horizontal_length_scale_m,
            settings.prior_configured_vertical_length_scale_m)


def with_kernel(settings, signal_sd, horizontal, vertical):
    """Return settings whose SE term has these values.

    The SE term lives in the prior_configured_* fields. The 'configured' prior uses them as set (or refitted
    from d0). The ensemble-derived priors overwrite them here with their own SE term (for 'ensemble', the floor),
    so the user's configured values never affect those priors.
    """
    return replace(settings, prior_configured_signal_sd=signal_sd,
                   prior_configured_horizontal_length_scale_m=horizontal,
                   prior_configured_vertical_length_scale_m=vertical)


def make_prior(settings, axes):
    """Return (prior, settings with the hyperparameters it uses) for settings.gp_prior.

    'd0_fit' needs the field's d0 readings, so run.case fits it (fit_se); here it starts as 'configured'.
    """
    if settings.gp_prior == 'ensemble_hyperparameters':
        settings = ensemble_hyperparameters(settings, axes)
    if settings.gp_prior in ('configured', 'd0_fit'):
        if settings.prior_configured_mean == 0:
            return Prior(settings, axes[2]), settings
        return FieldPrior(settings, axes, constant=settings.prior_configured_mean), settings
    moments = library(settings, axes)
    if settings.gp_prior == 'moment_matched':
        horizontal, vertical = moments['constant_lengths']
        cfg = with_kernel(settings, moments['constant_sd'], horizontal, vertical)
        return FieldPrior(cfg, axes, constant=moments['constant']), cfg
    horizontal, vertical = moments['residual_lengths']
    if settings.gp_prior == 'modulated':
        cfg = with_kernel(settings, float(np.sqrt(np.mean(moments['sd_field']**2))), horizontal, vertical)
        return FieldPrior(cfg, axes, mean_field=moments['mean'], sd_field=moments['sd_field']), cfg
    if settings.gp_prior == 'ensemble':
        # The floor models truth outside the ensemble span; below the configured minimum it is only regularization.
        floor = moments['floor_sd']
        if floor > settings.prior_ensemble_floor_sd:
            horizontal, vertical = moments['floor_lengths']
        floor = max(floor, settings.prior_ensemble_floor_sd)
        shrinkage = settings.prior_ensemble_shrinkage
        if shrinkage > 0:
            # The SE target uses the ensemble's own correlation lengths; the floor joins its SD field.
            cfg = with_kernel(settings, floor, *moments['residual_lengths'])
            sd = np.sqrt(shrinkage * moments['sd_field']**2 + floor**2)
            return FieldPrior(cfg, axes, mean_field=moments['mean'], residuals=np.sqrt(1 - shrinkage)
                              * moments['residuals'], sd_field=sd), cfg
        cfg = with_kernel(settings, floor, horizontal, vertical)
        return FieldPrior(cfg, axes, mean_field=moments['mean'], residuals=moments['residuals']), cfg
    raise ValueError(f'Unknown gp_prior {settings.gp_prior!r}. Choose from {", ".join(GP_PRIORS)}.')


def se_nll(log_theta, samples, noise_variance, fit_mean=True):
    """Return (negative log marginal likelihood, constant mean) of point readings under an SE GP.

    samples is a list of (xyz, values), one per field, treated as independent draws with the same
    hyperparameters. log_theta is log(signal SD, horizontal length, vertical length). With fit_mean the
    shared constant mean is profiled out by generalized least squares, c = sum 1'K^-1 y / sum 1'K^-1 1,
    so the optimizer only searches the three kernel values; otherwise the mean is 0.
    """
    sd, horizontal, vertical = np.exp(log_theta)
    factors, solves = [], []
    for xyz, values in samples:
        k = cdist(xyz[:, :2], xyz[:, :2], 'sqeuclidean') * (-.5 / horizontal**2)
        k -= .5 * ((xyz[:, 2:] - xyz[:, 2:].T) / vertical)**2
        k = sd**2 * np.exp(k)
        k.flat[::len(k) + 1] += noise_variance
        try:
            factor = cho_factor(k, lower=True)
        except np.linalg.LinAlgError:
            return 1e12, 0.
        factors.append(factor)
        solves.append(cho_solve(factor, np.column_stack((values, np.ones(len(values))))))
    mean = 0.
    if fit_mean:
        mean = sum(s[:, 0].sum() for s in solves) / sum(s[:, 1].sum() for s in solves)
    nll = 0.
    for factor, solve, (_, values) in zip(factors, solves, samples):
        residual_solve = solve[:, 0] - mean * solve[:, 1]
        nll += .5 * (values - mean) @ residual_solve + np.log(np.diag(factor[0])).sum()
    return float(nll), float(mean)


def configured_nll(log_theta, xyz, values, noise_variance):
    """se_nll for one set of readings with the constant mean profiled out."""
    return se_nll(log_theta, [(xyz, values)], noise_variance, fit_mean=True)


def fit_se(settings, samples, noise_variance):
    """Return 'configured' settings whose SE SD and lengths (and mean if prior_fit_mean) maximize se_nll."""
    lower = np.log(settings.prior_configured_d0_fit_lower_bounds)
    upper = np.log(settings.prior_configured_d0_fit_upper_bounds)
    start = np.clip(np.log(kernel(settings)), lower + 1e-4, upper - 1e-4)
    result = minimize(lambda theta: se_nll(theta, samples, noise_variance, settings.prior_fit_mean)[0], start,
                      method='L-BFGS-B', bounds=list(zip(lower, upper)))
    mean = se_nll(result.x, samples, noise_variance, settings.prior_fit_mean)[1]
    return replace(with_kernel(settings, *np.exp(result.x)), prior_configured_mean=mean, gp_prior='configured')


def fit_configured_to_d0(settings, xyz, values, noise_variance):
    """Return settings with the SE prior fitted to one field's d0 readings (see fit_se)."""
    return fit_se(settings, [(xyz, values)], noise_variance)


def ensemble_hyperparameters(settings, axes):
    """Fit the SE prior to simulator fields: the same fit as 'd0_fit', pooled over ENSEMBLE_FIT_FIELDS
    prior-ensemble fields, each read at ENSEMBLE_FIT_POINTS random grid nodes with the d0 noise variance."""
    key = ('se', ensemble_key(settings), settings.prior_ensemble_library, settings.prior_fit_mean,
           tuple(settings.prior_configured_d0_fit_lower_bounds), tuple(settings.prior_configured_d0_fit_upper_bounds),
           settings.measurement_noise_variance_d0, kernel(settings))
    if key not in _LIBRARIES:
        moments = library(settings, axes)
        # Library residuals are member minus mean on the (y, x, z) grid, so mean + residual is the member.
        mean, residuals = moments['mean'], moments['residuals']
        x, y, z = axes
        rng = np.random.default_rng(8)
        samples = []
        for member in rng.choice(residuals.shape[-1], min(ENSEMBLE_FIT_FIELDS, residuals.shape[-1]), replace=False):
            iy, ix, iz = (rng.integers(n, size=ENSEMBLE_FIT_POINTS) for n in mean.shape)
            samples.append((np.column_stack((x[ix], y[iy], z[iz])), mean[iy, ix, iz] + residuals[iy, ix, iz, member]))
        _LIBRARIES[key] = fit_se(settings, samples, settings.measurement_noise_variance_d0)
    return _LIBRARIES[key]


def adapt_to_readings(prior, xyz, values, noise_variance):
    """Inflate the prior covariance and shift its mean to fit initial readings (EnKF-style adaptation).

    One scale lambda multiplies every field-covariance term and one constant c shifts the mean. Both
    maximize the marginal likelihood of the readings; c is profiled out by generalized least squares.
    A matched ensemble gives lambda near 1, while an underdispersed or biased one is widened and
    re-centred. Returns (adapted prior, its settings, lambda, c).
    """
    survey = Survey('Initial points', xyz, 0.)
    base = prior.covariance(survey, survey)
    residual = values - prior.mean(survey)
    ones = np.ones(len(values))

    def profile(log_scale):
        k = np.exp(log_scale) * base
        k.flat[::len(k) + 1] += noise_variance
        factor = cho_factor(k, lower=True)
        shift = (ones @ cho_solve(factor, residual)) / (ones @ cho_solve(factor, ones))
        r = residual - shift
        return .5 * r @ cho_solve(factor, r) + np.log(np.diag(factor[0])).sum(), shift

    best = minimize(lambda v: profile(v[0])[0], [0.], method='L-BFGS-B', bounds=[(np.log(.05), np.log(400))]).x[0]
    scale, shift = float(np.exp(best)), float(profile(best)[1])
    root = np.sqrt(scale)
    signal, horizontal, vertical = kernel(prior.settings)
    cfg = with_kernel(prior.settings, signal * root, horizontal, vertical)
    adapted = FieldPrior(cfg, prior.axes, constant=prior.constant + shift, mean_field=prior.mean_field,
                         residuals=None if prior.residuals is None else prior.residuals * root,
                         sd_field=None if prior.sd_field is None else prior.sd_field * root)
    return adapted, cfg, scale, shift
