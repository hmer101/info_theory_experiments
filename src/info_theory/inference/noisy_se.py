"""Fit a zero-mean squared-exponential GP with unknown measurement noise."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def scale_inputs(points, length_scales, groups):
    points = np.atleast_2d(np.asarray(points, dtype=float))
    divisors = np.full(points.shape[1], np.nan)
    for length_scale, columns in zip(np.atleast_1d(length_scales), groups, strict=True):
        divisors[list(columns)] = length_scale
    if np.isnan(divisors).any():
        raise ValueError('Length-scale groups must cover every input column.')
    return points / divisors


def cf_squared_exponential(points, other, signal_sd, length_scales, groups=None):
    if groups is None:
        distances = cdist(np.atleast_2d(points), np.atleast_2d(other), 'sqeuclidean')
        distances /= length_scales ** 2
    else:
        scaled = scale_inputs(points, length_scales, groups)
        scaled_other = scale_inputs(other, length_scales, groups)
        distances = cdist(scaled, scaled_other, 'sqeuclidean')
    return signal_sd ** 2 * np.exp(-distances / 2)


def _log_parameter_nll(log_parameters, points, readings, groups):
    signal_sd, *length_scales, noise_sd = np.exp(log_parameters)
    if groups is None:
        scaled = np.atleast_2d(points)
        length = length_scales[0]
    else:
        scaled = scale_inputs(points, length_scales, groups)
        length = 1.
    distances = cdist(scaled, scaled)
    covariance = signal_sd ** 2 * np.exp(-distances ** 2 / (2 * length ** 2))
    covariance.flat[::len(readings) + 1] += noise_sd ** 2 + 1e-8 * signal_sd ** 2
    try:
        lower = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return 1e10
    whitened = solve_triangular(lower, readings, lower=True, check_finite=False)
    alpha = solve_triangular(lower.T, whitened, check_finite=False)
    nll = 0.5 * readings @ alpha + np.log(np.diag(lower)).sum()
    return float(nll) if np.isfinite(nll) else 1e10


def fit_gp_hyperparameters(points, readings, hyp0, display=None, lb=None, ub=None, groups=None):
    """Fit signal SD, one length per input group, and noise SD by marginal likelihood."""
    if lb is None or ub is None or np.size(lb) == 0 or np.size(ub) == 0:
        lb, ub = (0.01, 1, 0.05), (50, 100, 5)
    lower = np.asarray(lb, dtype=float).ravel()
    upper = np.asarray(ub, dtype=float).ravel()
    initial = np.asarray(hyp0, dtype=float).ravel()
    expected = 3 if groups is None else len(groups) + 2
    if not initial.size == lower.size == upper.size == expected:
        raise ValueError('Initial parameters and bounds need a signal SD, one length per group, and a noise SD.')
    initial = np.clip(initial, lower * 1.0001, upper * 0.9999)
    readings = np.asarray(readings, dtype=float).ravel()
    result = minimize(_log_parameter_nll, np.log(initial), args=(points, readings, groups), method='SLSQP',
                      bounds=list(zip(np.log(lower), np.log(upper))),
                      options={'ftol': 1e-14, 'maxiter': 1000})
    if display not in (None, '', 'off', 'none'):
        print(f'{result.message} (negative log likelihood {result.fun:.10g}, {result.nfev} evaluations)')
    return np.exp(result.x)
