from dataclasses import dataclass

import numpy as np

PILOT_LAYOUTS = ('surface', 'casts', 'uniform', 'halton', 'hybrid')


@dataclass(frozen=True)
class ObservationSettings:
    # Compare standard boat layouts with layouts guided by the observed camera outline.
    enable_informed_placement: bool = False

    # Positive depth below the surface for the surface probe.
    surface_probe_depth_m: float = 0.5
    # Horizontal spacing of surface readings, before applying stride.
    surface_sample_spacing_m: float = 1
    # Horizontal spacing of winch cast stations, before applying stride.
    winch_station_spacing_m: float = 15
    # Vertical interval between readings in a winch cast, before applying stride.
    winch_depth_interval_m: float = 0.25
    # Rendering resolution of the simulated camera image in metres.
    camera_pixel_spacing_m: float = 0.1
    # Spacing of camera observations assimilated by the GP, in metres (was 5 before 2026-12-07).
    camera_detection_spacing_m: float = 2.5
    # Depth at which the contribution to projected brightness is halved.
    camera_attenuation_half_depth_m: float = 2
    # Scale factor on the depth-weighted integral when reporting brightness.
    camera_brightness_gain: float = 1
    # Brightness added to every pixel after scaling the depth-weighted integral.
    camera_brightness_offset: float = 0
    # Threshold on the depth-weighted integral for a positive outline classification.
    camera_detection_threshold: float = 0.8

    # Independent point-measurement variances in concentration units squared.
    measurement_noise_variance_surface: float = .01
    measurement_noise_variance_winch: float = .01
    measurement_noise_variance_d0: float = .01
    measurement_noise_variance_grid: float = .01

    # Camera variance before outline thresholding, in projected-integral units squared.
    measurement_noise_variance_camera: float = .04
    # Camera variance in observed brightness units squared when using the brightness likelihood.
    measurement_noise_variance_camera_brightness: float = .04

    # Keep every nth surface position in both horizontal directions. Use 1 for all positions.
    surface_grid_stride: int = 1
    # Keep every nth winch station in both horizontal directions. Use 1 for all stations.
    winch_station_stride: int = 1
    # Keep every nth vertical reading in a cast. Use 1 for all readings.
    winch_profile_stride: int = 1

    # Initial probe readings; only the 'd0_fit' prior uses them, to fit SE hyperparameters.
    # 128 is the fewest with no failed fits on multi_peak (2_test_results/d0_size_sweep_2026-12-07).
    initial_point_count: int = 128
    # Uniform and Halton sample in 3D. Surface and casts use shallow points and profiles, respectively.
    # Hybrid divides the points between the surface and water column.
    initial_point_layout: str = 'halton'
    # Seed for fixed initial survey sites, shared by the noise repetitions.
    initial_point_layout_seed: int = 602

    # Readings per initial cast. For casts, initial_point_count must be a multiple of this value.
    initial_cast_readings_per_station: int = 8

    # Horizontal correlation length of outline boundary noise. Use 0 to disable it.
    camera_boundary_correlation_m: float = 0.
    # SD of spatially correlated outline noise before thresholding. Use 0 to disable it.
    camera_boundary_noise_sd: float = 0.

    def __post_init__(self):
        variances = (self.measurement_noise_variance_surface, self.measurement_noise_variance_winch,
                     self.measurement_noise_variance_d0, self.measurement_noise_variance_grid,
                     self.measurement_noise_variance_camera, self.measurement_noise_variance_camera_brightness)
        if not all(np.isfinite(value) and value > 0 for value in variances):
            raise ValueError('Measurement noise variances must be finite and strictly positive.')

    @property
    def d0_noise_sd(self):
        return float(np.sqrt(self.measurement_noise_variance_d0))


@dataclass(frozen=True)
class DenseSurveySettings:
    """Set the survey resolution and test grid for the dense experimental runs."""

    # Surface reading spacing for the dense study.
    surface_sample_spacing_m: float = 1
    # Vertical reading interval for dense winch casts.
    winch_depth_interval_m: float = .1
    # Target grid dimensions for the dense study.
    target_grid_shape: tuple[int, int, int] = (12, 12, 8)
