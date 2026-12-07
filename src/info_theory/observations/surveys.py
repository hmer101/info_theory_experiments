from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from info_theory.fields.truth import grid
from info_theory.observations.settings import PILOT_LAYOUTS


@dataclass(frozen=True)
class Survey:
    name: str
    xyz: np.ndarray
    sd: float
    kind: str = 'point'


@dataclass(frozen=True)
class Readings:
    survey: Survey
    values: np.ndarray


def pilot_sites(settings, layout, count, seed):
    if layout not in PILOT_LAYOUTS:
        raise ValueError(f'Unknown pilot layout {layout!r}. Choose from {", ".join(PILOT_LAYOUTS)}.')
    if count == 0:
        return np.empty((0, 3))
    width, depth = settings.domain_width_m, settings.domain_depth_m
    lower, upper = [0, 0, -depth], [width, width, 0]
    if layout == 'uniform':
        return np.random.default_rng(seed).uniform(lower, upper, (count, 3))
    points = qmc.scale(qmc.Halton(3, seed=seed).random(count), lower, upper)
    if layout == 'surface':
        points[:, 2] = -settings.surface_probe_depth_m
    elif layout == 'casts':
        readings = settings.initial_cast_readings_per_station
        if readings < 1 or count % readings:
            raise ValueError('The pilot reading count must be a multiple of initial_cast_readings_per_station.')
        stations = points[:count // readings, :2]
        depths = -(np.arange(readings) + .5) * depth / readings
        points = np.column_stack((np.repeat(stations, readings, axis=0), np.tile(depths, len(stations))))
    elif layout == 'hybrid':
        points[:count // 2, 2] = -settings.surface_probe_depth_m
    return points


def xy_lattice(size, spacing, offset=0):
    n = max(1, int(size / spacing))
    axis = ((np.arange(n) - (n - 1) / 2 + offset) * spacing + size / 2) % size
    return grid(axis, axis, [0.])


def boats(settings, offset=0):
    surface = xy_lattice(settings.domain_width_m, settings.surface_sample_spacing_m, offset)
    surface = surface.reshape(int(np.sqrt(len(surface))), -1, 3)[::settings.surface_grid_stride,
                                                                ::settings.surface_grid_stride].reshape(-1, 3)
    surface[:, 2] = -settings.surface_probe_depth_m
    stations = xy_lattice(settings.domain_width_m, settings.winch_station_spacing_m, offset)
    stations = stations.reshape(int(np.sqrt(len(stations))), -1, 3)[::settings.winch_station_stride,
                                                                    ::settings.winch_station_stride].reshape(-1, 3)
    depths = -np.arange(0, settings.domain_depth_m + 1e-9, settings.winch_depth_interval_m)[::settings.winch_profile_stride]
    profiles = np.repeat(stations, len(depths), axis=0)
    profiles[:, 2] = np.tile(depths, len(stations))
    return (Survey('Surface', surface, np.sqrt(settings.measurement_noise_variance_surface)),
            Survey('Winch', profiles, np.sqrt(settings.measurement_noise_variance_winch)))


def camera(settings, kind='outline'):
    variance = (settings.measurement_noise_variance_camera if kind == 'outline'
                else settings.measurement_noise_variance_camera_brightness)
    spacing = settings.domain_width_m / max(1, int(settings.domain_width_m / settings.camera_detection_spacing_m))
    return Survey('Camera', xy_lattice(settings.domain_width_m, spacing), np.sqrt(variance), kind)


def regular_cell_indices(cells, count):
    """Select evenly spaced grid cells, including the upper endpoint for a single reading."""
    positions = np.linspace(1, cells, count) if count != 1 else np.array([cells])
    return np.unique(np.floor(positions + .5).astype(int)) - 1


def reference(axes, noise):
    x, y, z = (axis[regular_cell_indices(len(axis), count)] for axis, count in zip(axes, (10, 10, 5)))
    return Survey('Grid', grid(x, y, z), noise)


def guided(boat_surveys, mask, settings, rng):
    eligible = mask.survey.xyz[mask.values.astype(bool), :2]
    if not len(eligible):
        return None
    half_patch = settings.domain_width_m / (2 * max(1, int(settings.domain_width_m / settings.camera_detection_spacing_m)))
    result = []
    for survey in boat_surveys:
        stations, inverse = np.unique(survey.xyz[:, :2], axis=0, return_inverse=True)
        indices = np.tile(rng.permutation(len(eligible)), int(np.ceil(len(stations) / len(eligible))))
        xy = eligible[indices[:len(stations)]] + rng.uniform(-half_patch, half_patch, stations.shape)
        xyz = survey.xyz.copy()
        xyz[:, :2] = xy[inverse]
        result.append(Survey(survey.name, xyz, survey.sd))
    return tuple(result)
