"""Features and neighborhood forecasts from observed pilot surveys."""

import numpy as np
from scipy.spatial.distance import cdist


def pilot_features(values, survey, cfg):
    columns = [np.ones(values.shape[1])]
    for depth in (np.ones(len(survey.xyz), dtype=bool),
                  survey.xyz[:, 2] >= -cfg.domain_depth_m / 2,
                  survey.xyz[:, 2] < -cfg.domain_depth_m / 2):
        piece = values[depth]
        if not len(piece):
            columns.extend(np.zeros(values.shape[1]) for _ in range(4))
            continue
        columns.extend((piece.mean(axis=0), piece.std(axis=0), piece.max(axis=0),
                        np.mean(np.maximum(piece - 2 * cfg.d0_noise_sd, 0)**2, axis=0)))
    return np.column_stack(columns)


def spatial_forecast(readings, training_readings, training_gains, noise_sd):
    """Estimate conditional gain from simulated pilots with similar observed profiles."""
    distance = cdist(readings, training_readings, metric='sqeuclidean')
    neighbors = np.argpartition(distance, 31, axis=1)[:, :32]
    closest = np.take_along_axis(distance, neighbors, axis=1)
    relative = closest - closest.min(axis=1, keepdims=True)
    scale = np.maximum(2 * noise_sd**2, np.median(relative, axis=1, keepdims=True))
    likelihood = np.exp(-relative / scale)
    likelihood /= likelihood.sum(axis=1, keepdims=True)
    return np.einsum('ij,ijk->ik', likelihood, training_gains[neighbors])
