"""Planning and parameter checks for reference and sensitivity runs."""

from dataclasses import fields, replace

from info_theory.fields.settings import REFERENCE_TRUTH_SHAPES
from info_theory.inference.priors import GP_PRIORS
from info_theory.inference.settings import COMPARISON_PRIOR_LABELS
from info_theory.observations.settings import PILOT_LAYOUTS
from info_theory.studies.settings import SWEEP_CONDITIONS


def cases(mode, settings, count, shapes=None, baseline_only=False, sweep_conditions=SWEEP_CONDITIONS):
    if mode == 'pilot':
        for replicate in range(count):
            name = 'reference' if replicate == 0 else f'reference_{replicate}'
            yield name, 'reference', replicate, 'regular', settings
        return
    qualities = (
        ('baseline', settings), ('sparse_surface', replace(settings, surface_grid_stride=settings.surface_grid_stride * 2)),
        ('sparse_stations', replace(settings, winch_station_stride=settings.winch_station_stride * 2)),
        ('sparse_profiles', replace(settings, winch_profile_stride=settings.winch_profile_stride * 2)),
        ('coarse_camera', replace(settings, camera_detection_spacing_m=settings.camera_detection_spacing_m * 2)),
        ('noisy_points', replace(settings,
                                 measurement_noise_variance_surface=9 * settings.measurement_noise_variance_surface,
                                 measurement_noise_variance_winch=9 * settings.measurement_noise_variance_winch,
                                 measurement_noise_variance_d0=9 * settings.measurement_noise_variance_d0,
                                 measurement_noise_variance_grid=9 * settings.measurement_noise_variance_grid)),
        ('uncertain_outline', replace(settings, measurement_noise_variance_camera=4 * settings.measurement_noise_variance_camera)),
        ('shifted', settings),
    )
    variants = dict(qualities)
    for shape in shapes or REFERENCE_TRUTH_SHAPES:
        for replicate in range(count):
            for label in ('baseline',) if baseline_only else sweep_conditions:
                layout = 'shifted' if label == 'shifted' else 'regular'
                yield f'{shape}_{label}_{replicate}', shape, replicate, layout, variants[label]


def validate(settings, run):
    positive = [f.name for f in fields(settings) if f.name.endswith(('_spacing_m', '_interval_m', '_sd', '_scale_m'))
                and f.name != 'camera_boundary_noise_sd']
    if (settings.outline_predictive_draw_count < 2 or settings.rmse_predictive_draw_count < 2
            or not isinstance(settings.initial_point_count, int) or settings.initial_point_count < 0 or min(run.replicates, run.workers) < 1
            or min(settings.camera_boundary_noise_sd, settings.camera_boundary_correlation_m) < 0 or any(getattr(settings, key) <= 0 for key in positive)
            or min(settings.domain_width_m, settings.domain_depth_m, settings.camera_attenuation_half_depth_m, settings.prediction_chunk_size,
                   settings.surface_grid_stride, settings.winch_station_stride, settings.winch_profile_stride) <= 0
            or not 0 < settings.surface_probe_depth_m <= settings.domain_depth_m or abs(settings.target_shift_cells) >= .5
            or settings.target_jitter_fraction <= 0 or not 0 < settings.plume_region_threshold_fraction <= 1
            or len(settings.target_grid_shape) != 3 or min(settings.target_grid_shape) < 1):
        raise ValueError('Invalid settings, replicate count or draw count')
    if settings.initial_point_layout not in PILOT_LAYOUTS:
        raise ValueError(f'Invalid initial_point_layout. Choose from {", ".join(PILOT_LAYOUTS)}.')
    if settings.initial_cast_readings_per_station < 1 or (settings.initial_point_layout == 'casts'
            and settings.initial_point_count % settings.initial_cast_readings_per_station):
        raise ValueError('initial_point_count must be a multiple of initial_cast_readings_per_station for casts.')
    if run.camera_kind not in ('outline', 'brightness') or set(run.truth_shapes) - set(REFERENCE_TRUTH_SHAPES):
        raise ValueError('Invalid camera_kind or truth_shapes in RunSettings.')
    if set(run.sweep_conditions) - set(SWEEP_CONDITIONS) or not run.sweep_conditions:
        raise ValueError('Invalid or empty RunSettings.sweep_conditions.')
    if run.regret_region not in ('whole', 'plume'):
        raise ValueError('RunSettings.regret_region must be whole or plume.')
    bounds = tuple(zip(settings.prior_configured_d0_fit_lower_bounds, settings.prior_configured_d0_fit_upper_bounds))
    if len(bounds) != 3 or any(not 0 < lower < upper for lower, upper in bounds):
        raise ValueError('Set three positive, increasing d0 GP parameter bounds.')
    if settings.gp_prior not in GP_PRIORS:
        raise ValueError(f'Invalid gp_prior. Choose from {", ".join(GP_PRIORS)}.')
    if not settings.comparison_priors or set(settings.comparison_priors) - set(COMPARISON_PRIOR_LABELS):
        raise ValueError(f'Set comparison_priors from {", ".join(COMPARISON_PRIOR_LABELS)}.')
    if 'd0_fit' in settings.comparison_priors and settings.initial_point_count < 1:
        raise ValueError("The 'd0_fit' prior needs initial_point_count >= 1.")
    if settings.outline_approximation not in ('ep', 'laplace'):
        raise ValueError('outline_approximation must be ep or laplace.')
