from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

REFERENCE_TRUTH_SHAPES = ('reference', 'shallow', 'deep', 'narrow')
PLUME_FAMILIES = ('multi_peak',)


@dataclass(frozen=True)
class DomainSettings:
    # Side length of the square study area in metres.
    domain_width_m: float = 50
    # Water-column depth in metres. The simulator uses z from minus this depth to zero.
    domain_depth_m: float = 5


def simulator_settings():
    """Return fresh settings for the reference 3D advection-diffusion simulator."""
    # '3d_advection_diffusion' labels this standalone experiment.
    cfg = SimpleNamespace(experiment_profile='3d_advection_diffusion')

    # Run control
    cfg.use_oceananigans = False  # 3-D advection-diffusion exists only as the Python backend
    # 'advection_diffusion' is the factory key for this simulator. The nz setting enables 3D.
    cfg.oceananigans_model = 'advection_diffusion'

    # Reproducibility and domain
    cfg.random_seed = 10
    cfg.Lx = 100  # domain size, x (m)
    cfg.Ly = 100  # domain size, y (m)
    cfg.Lz = 5    # domain depth, z (m); z runs from -Lz (bottom) to 0 (surface)
    cfg.nx = 50   # grid cells, x (count)
    cfg.ny = 50   # grid cells, y (count)
    cfg.nz = 10   # grid cells, z (count)
    cfg.T = 3600  # total simulated duration (s)
    cfg.dt = 10   # simulation timestep (s)
    cfg.save_interval = 20  # ground-truth frame save interval (s)

    # Ground-truth dynamics and observations
    cfg.diffusion_on = True  # True;
    cfg.kappa_true = 0.013   # true diffusivity, horizontal (m^2/s)
    # Vertical mixing is much weaker than horizontal. kappa_z_true = kappa_true would
    # spread features ~sqrt(2*kappa*t) = 5 m by t = 1000 s, erasing depth structure.
    cfg.kappa_z_true = 1e-4  # true diffusivity, vertical (m^2/s)
    cfg.ux_true = 0.0038     # true advection velocity, x (m/s)
    cfg.uy_true = 0.0017     # true advection velocity, y (m/s)
    cfg.measurement_noise_variance = 0.01   # measurement noise variance (concentration units^2)

    # Planar features have depth profiles. Elevation runs from -Lz at the bottom to 0 at the surface.
    # An infinite vertical width removes the depth dependence.
    cfg.background_offset = 0.08     # background concentration offset (concentration units)
    cfg.background_amplitude = 0.05  # background sinusoid amplitude (concentration units)
    cfg.background_x_scale = 18.0    # background sinusoid length scale, x (m)
    cfg.background_y_scale = 21.0    # background sinusoid length scale, y (m)
    cfg.background_z_scale = 3.0     # background e-folding depth, exp(z / scale) (m)
    cfg.peaks = np.array([[4.8, 22, 46, 5.2],
                          [4.1, 66, 72, 7.8],
                          [3.4, 80, 24, 4.8],
                          [2.9, 40, 20, 5.5],
                          [2.3, 58, 42, 3.8]])  # [amplitude (concentration units), x centre (m), y centre (m), width (m)]
    cfg.peaks_z = np.array([[-1.0, 0.8],
                            [-3.5, 1.0],
                            [-2.0, 0.6],
                            [-4.0, 0.8],
                            [-1.5, 1.2]])  # one row per peak: [z centre (m), vertical width (m)]
    cfg.ridge_1 = np.array([48, 8, 12, 14, 1.5, 4.0])  # [x centre (m), bend (m), y offset (m), wavelength (m), amplitude (concentration units), width (m)]
    cfg.ridge_2 = np.array([30, 6, 8, 13, 1.1, 3.0])   # [y centre (m), bend (m), x offset (m), wavelength (m), amplitude (concentration units), width (m)]
    cfg.ridge_1_z = np.array([-2.5, 1.0])  # [z centre (m), vertical width (m)]
    cfg.ridge_2_z = np.array([-0.8, 0.7])  # [z centre (m), vertical width (m)]
    cfg.islands = np.array([[1.6, 14, 80, 3.2],
                            [1.3, 90, 60, 2.8]])  # [amplitude (concentration units), x centre (m), y centre (m), width (m)]
    cfg.islands_z = np.array([[-3.0, 0.7],
                              [-0.5, 0.6]])  # one row per island: [z centre (m), vertical width (m)]
    cfg.c_limit = np.array([0, 2])  # colour-axis / concentration display limits (concentration units)
    cfg.plot_min_concentration = 0.15  # cells below this are hidden in the 3-D plots; just above the background (concentration units)

    # Survey and Gaussian process (survey + fit at t = 0, then at the slider time on each Refit)
    cfg.num_obs_t1_x = 10  # survey grid points, x (count)
    cfg.num_obs_t1_y = 10  # survey grid points, y (count)
    cfg.num_obs_t1_z = 5   # survey grid points, z (count); picked evenly from the nz grid layers, like x and y
    cfg.sigma_n_0 = 0.01  # GP measurement noise std, initial fit (concentration units)
    cfg.sigma_f_0 = 5     # GP signal std, initial fit (concentration units)
    cfg.l_0 = 5           # GP length scale, horizontal (x, y), initial fit (m)
    cfg.l_z_0 = 1         # GP length scale, vertical (z), initial fit (m)
    # 'off', 'none', or None suppress optimizer progress. 'iter' or 'final' enable reporting.
    cfg.gp_fit_display = 'off'
    # Bounds on fitted GP hyperparameters [sigma_f; l; l_z; sigma_n] (sigma_n floor: half the measurement sd)
    cfg.gp_hyper_lb = np.array([0.01, 1, 0.1, 0.05])  # (concentration units; m; m; concentration units)
    cfg.gp_hyper_ub = np.array([50, 100, 50, 5])      # (concentration units; m; m; concentration units)
    cfg.gp_chunk_size = 5000  # grid points per GP posterior-mean chunk (memory control)
    return cfg
