"""Simulator plume recipes and field-library generation shared by the cohort and the prior ensemble."""

import numpy as np

from info_theory.fields.settings import PLUME_FAMILIES, simulator_settings
from info_theory.fields.truth import synthetic_field
from info_theory.result_io import save_npz

FAMILIES = PLUME_FAMILIES


def simulator_config(settings, family, rng):
    cfg = simulator_settings()
    cfg.Lx = cfg.Ly = settings.domain_width_m
    cfg.Lz = settings.domain_depth_m
    cfg.nz = max(cfg.nz, round(cfg.Lz / .25))
    cfg.background_offset = rng.uniform(.015, .13)
    cfg.background_amplitude = rng.uniform(0, cfg.background_offset)
    cfg.background_z_scale = rng.uniform(.5, 5)
    cfg.islands = np.empty((0, 4))
    cfg.islands_z = np.empty((0, 2))
    cfg.ridge_1[4] = cfg.ridge_2[4] = 0
    if family == 'smooth_high_contrast':
        # Broad overlapping features stay well resolved by both the boats and the camera.
        cfg.background_offset = rng.uniform(.02, .07)
        cfg.background_amplitude = 0.
        cfg.background_z_scale = np.inf
        count = int(rng.integers(1, 3))
        amplitudes = rng.uniform(3., 5., count)
        amplitudes[1:] *= .65
        centers = rng.uniform(.34, .66, (count, 2)) * cfg.Lx
        widths = rng.uniform(.20, .26, count) * cfg.Lx
        depths = -rng.uniform(.30, .55, count) * cfg.Lz
        vertical_widths = rng.uniform(.26, .34, count) * cfg.Lz
        cfg.peaks = np.column_stack((amplitudes, centers, widths))
        cfg.peaks_z = np.column_stack((depths, vertical_widths))
        return cfg
    if family == 'multi_peak':
        # 2-4 overlapping features of similar size spread across the box: irregular, non-oval outlines
        # whose variability is roughly uniform in space, so a stationary kernel is a reasonable model.
        cfg.background_offset = rng.uniform(.02, .07)
        cfg.background_amplitude = 0.
        cfg.background_z_scale = np.inf
        count = int(rng.integers(2, 5))
        amplitudes = rng.uniform(1.5, 4., count)
        centers = rng.uniform(.15, .85, (count, 2)) * cfg.Lx
        widths = rng.uniform(.09, .15, count) * cfg.Lx
        depths = -rng.uniform(.2, .75, count) * cfg.Lz
        vertical_widths = rng.uniform(.15, .28, count) * cfg.Lz
        cfg.peaks = np.column_stack((amplitudes, centers, widths))
        cfg.peaks_z = np.column_stack((depths, vertical_widths))
        return cfg
    if family not in ('shallow', 'deep', 'compact', 'broad', 'multiple', 'ridge', 'stratified', 'combined',
                      'surface_ridge', 'bottom_cluster'):
        raise ValueError(f'Unknown simulator family: {family!r}')
    count = int(rng.integers(2, 6)) if family in ('multiple', 'combined', 'bottom_cluster') else 1
    depth = rng.uniform(-4.65, -.35, count)
    width = rng.uniform(2, 8, count)
    if family == 'shallow':
        depth = rng.uniform(-1.2, -.12, count)
    elif family in ('deep', 'bottom_cluster'):
        depth = rng.uniform(-4.8, -3.3, count)
    elif family == 'compact':
        width = rng.uniform(.55, 1.6, count)
    elif family == 'broad':
        width = rng.uniform(9, 15, count)
    centers = rng.uniform(.08, .92, (2, count)) * cfg.Lx
    vertical_width = rng.uniform(.25, 1.35, count)
    cfg.peaks = np.column_stack((rng.uniform(.65, 4.8, count), centers.T, width))
    cfg.peaks_z = np.column_stack((depth, vertical_width))
    if family in ('ridge', 'combined', 'stratified', 'surface_ridge'):
        amplitude = rng.uniform(.35, 2.7)
        ridge = [rng.uniform(.2, .8) * cfg.Lx, rng.uniform(2, 10), rng.uniform(0, 15),
                 rng.uniform(3, 10), amplitude, rng.uniform(.75, 5)]
        cfg.ridge_1 = np.array(ridge)
        cfg.ridge_1_z = np.array([rng.uniform(-4.5, -.35), rng.uniform(.25, 1.2)])
        if family == 'stratified':
            cfg.ridge_1[:3] = 0
            cfg.ridge_1[5] = cfg.Lx * 10
            cfg.peaks[0, 0] *= .25
        elif family in ('ridge', 'surface_ridge'):
            cfg.peaks[0, 0] *= .3
            if family == 'surface_ridge':
                cfg.ridge_1_z[0] = rng.uniform(-1.1, -.15)
    return cfg


def generate(cfg, output, size, seed=15027, selected=FAMILIES):
    rng = np.random.default_rng(seed)
    fields, families, indices, seeds = [], [], [], []
    for family in selected:
        for index in range(size):
            seed = int(rng.integers(2**32))
            simulator = simulator_config(cfg, family, np.random.default_rng(seed))
            axes, field = synthetic_field(simulator)
            if not np.isfinite(field).all():
                raise ValueError(f'Non-finite synthetic field for {family}, seed {seed}')
            fields.append(field)
            families.append(family)
            indices.append(index)
            seeds.append(seed)
        print(f'Generated {size} {family} simulator fields', flush=True)
    save_npz(output, **dict(zip('xyz', axes)), fields=np.stack(fields), family=families,
                        index=indices, seeds=seeds)
