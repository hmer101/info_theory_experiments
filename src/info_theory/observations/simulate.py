import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist

from info_theory.fields.truth import interpolate
from info_theory.observations.surveys import Readings, xy_lattice


def weights(settings, z):
    return np.exp2(z / settings.camera_attenuation_half_depth_m) * settings.domain_depth_m / len(z)


def project(axes, field, xy, settings):
    raw = np.empty(len(xy))
    z = axes[2]
    for start in range(0, len(xy), 2048):
        block = xy[start:start + 2048]
        xyz = np.repeat(block, len(z), axis=0)
        xyz[:, 2] = np.tile(z, len(block))
        raw[start:start + len(block)] = interpolate(axes, field, xyz).reshape(-1, len(z)) @ weights(settings, z)
    return raw


def boundary_covariance(xyz, other, settings):
    scale = settings.camera_boundary_correlation_m
    if scale <= 0 or settings.camera_boundary_noise_sd == 0:
        return 0.
    distance = cdist(xyz[:, :2], other[:, :2], metric='sqeuclidean')
    return settings.camera_boundary_noise_sd**2 * np.exp(-distance / (2 * scale**2))


def boundary_error(survey, settings, rng):
    cov = boundary_covariance(survey.xyz, survey.xyz, settings)
    return np.linalg.cholesky(cov + np.eye(len(survey.xyz)) * 1e-10) @ rng.standard_normal(len(survey.xyz))


def render_observed_outline(image, survey, settings, seed):
    axis = np.unique(survey.xyz[:, 0])
    rng = np.random.default_rng(seed)
    rng.normal(0, survey.sd, len(survey.xyz))
    errors = boundary_error(survey, settings, rng).reshape(len(axis), len(axis))
    xy = xy_lattice(settings.domain_width_m, settings.camera_pixel_spacing_m)
    coords = np.clip(xy[:, :2], axis[0], axis[-1])
    perturbation = RegularGridInterpolator((axis, axis), errors.T)(coords).reshape(image.shape)
    return (image - settings.camera_brightness_offset) / settings.camera_brightness_gain - settings.camera_detection_threshold + perturbation


def observe(axes, field, survey, settings, rng):
    noise = rng.normal(0, survey.sd, len(survey.xyz))
    if survey.kind == 'point':
        values = interpolate(axes, field, survey.xyz) + noise
    else:
        column = project(axes, field, survey.xyz, settings)
        if survey.kind == 'outline' and settings.camera_boundary_noise_sd > 0:
            noise += boundary_error(survey, settings, rng)
        values = ((column + noise) >= settings.camera_detection_threshold if survey.kind == 'outline'
                  else settings.camera_brightness_gain * column + settings.camera_brightness_offset + noise)
    return Readings(survey, values)


def render_image(axes, field, settings):
    xy = xy_lattice(settings.domain_width_m, settings.camera_pixel_spacing_m)
    return (settings.camera_brightness_gain * project(axes, field, xy, settings) + settings.camera_brightness_offset).reshape(
        int(np.sqrt(len(xy))), -1)


def truth_values(axes, field, designs, cfg):
    values = []
    for survey in designs:
        if survey.kind == 'point':
            values.append(interpolate(axes, field, survey.xyz))
        else:
            columns = np.repeat(survey.xyz, len(axes[2]), axis=0)
            columns[:, 2] = np.tile(axes[2], len(survey.xyz))
            values.append(interpolate(axes, field, columns).reshape(len(survey.xyz), -1)
                          @ weights(cfg, axes[2]))
    return values
