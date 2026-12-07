import numpy as np
from scipy.interpolate import RegularGridInterpolator

from info_theory.fields.settings import simulator_settings


def grid(x, y, z):
    return np.column_stack([a.ravel() for a in np.meshgrid(x, y, z, indexing='xy')])


def initial_field(settings, shape):
    cfg = simulator_settings()
    ratio = settings.domain_width_m / cfg.Lx
    cfg.Lx = cfg.Ly = settings.domain_width_m
    cfg.Lz = settings.domain_depth_m
    cfg.nz = max(cfg.nz, round(cfg.Lz / 0.25))
    for features in (cfg.peaks, cfg.islands):
        features[:, 1:] *= ratio
    for ridge in (cfg.ridge_1, cfg.ridge_2):
        ridge[[0, 1, 2, 3, 5]] *= ratio
    cfg.background_x_scale *= ratio
    cfg.background_y_scale *= ratio
    if shape != 'reference':
        depth = {'shallow': -1., 'deep': -3., 'narrow': -2.}[shape]
        x = settings.domain_width_m * (0.3 if shape == 'narrow' else 0.5)
        amplitude = 2 * 2 ** ((abs(depth) - 1) / 2)
        cfg.peaks = np.array([[amplitude, x, x, 1. if shape == 'narrow' else 5.]])
        cfg.peaks_z = np.array([[depth, 0.45]])
        cfg.islands = np.empty((0, 4))
        cfg.islands_z = np.empty((0, 2))
        cfg.ridge_1[4] = cfg.ridge_2[4] = cfg.background_amplitude = 0.
    return synthetic_field(cfg)


def synthetic_field(cfg):
    """Evaluate the synthetic plume recipe on the cell-centred grid."""
    x = (np.arange(cfg.nx) + .5) * (cfg.Lx / cfg.nx)
    y = (np.arange(cfg.ny) + .5) * (cfg.Ly / cfg.ny)
    z = -cfg.Lz + (np.arange(cfg.nz) + .5) * (cfg.Lz / cfg.nz)
    X, Y, Z = np.meshgrid(x, y, z)
    background_depth = np.exp(Z / cfg.background_z_scale)
    peaks_z, islands_z = cfg.peaks_z, cfg.islands_z
    ridge_1_z, ridge_2_z = cfg.ridge_1_z, cfg.ridge_2_z

    def depth_profile(z_centre, width):
        return np.exp(-((Z - z_centre) ** 2) / (2 * width ** 2))

    background = cfg.background_offset + cfg.background_amplitude * \
        np.sin(X / cfg.background_x_scale) * np.cos(Y / cfg.background_y_scale)
    c_0 = background * background_depth
    for peak, (z_centre, width) in zip(cfg.peaks, peaks_z, strict=True):
        c_0 = c_0 + peak[0] * np.exp(-((X - peak[1]) ** 2 + (Y - peak[2]) ** 2) / (2 * peak[3] ** 2)) \
            * depth_profile(z_centre, width)
    ridge_1_cfg = cfg.ridge_1
    ridge_1_center = ridge_1_cfg[0] + ridge_1_cfg[1] * np.sin((Y - ridge_1_cfg[2]) / ridge_1_cfg[3])
    c_0 = c_0 + ridge_1_cfg[4] * np.exp(-((X - ridge_1_center) ** 2) / (2 * ridge_1_cfg[5] ** 2)) \
        * depth_profile(*ridge_1_z)
    ridge_2_cfg = cfg.ridge_2
    ridge_2_center = ridge_2_cfg[0] + ridge_2_cfg[1] * np.cos((X + ridge_2_cfg[2]) / ridge_2_cfg[3])
    c_0 = c_0 + ridge_2_cfg[4] * np.exp(-((Y - ridge_2_center) ** 2) / (2 * ridge_2_cfg[5] ** 2)) \
        * depth_profile(*ridge_2_z)
    for island, (z_centre, width) in zip(cfg.islands, islands_z, strict=True):
        c_0 = c_0 + island[0] * np.exp(-((X - island[1]) ** 2 + (Y - island[2]) ** 2) / (2 * island[3] ** 2)) \
            * depth_profile(z_centre, width)
    c_0 = np.maximum(c_0, 0)
    return (x, y, z), c_0


def interpolate(axes, field, xyz):
    x, y, z = axes
    points = np.clip(xyz, [x[0], y[0], z[0]], [x[-1], y[-1], z[-1]])
    return RegularGridInterpolator((x, y, z), field.swapaxes(0, 1))(points)


def target_lattice(extents, shape, shift):
    axes = [(np.arange(n) + 0.5 + shift) * length / n for length, n in zip(extents, shape)]
    axes[2] -= extents[2]
    return grid(*axes)


def targets(settings):
    extents = (settings.domain_width_m, settings.domain_width_m, settings.domain_depth_m)
    return target_lattice(extents, settings.target_grid_shape, settings.target_shift_cells)
