"""Evolve a 3D plume with advection–diffusion and refit a GP at a selected time.

Run with python -m info_theory.studies.dynamics. The PNG and NPZ hold the first
fit at t = 0. Move the time slider and select Refit to survey a later frame.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg

from info_theory.fields.advection_diffusion import step_advection_diffusion
from info_theory.fields.settings import simulator_settings
from info_theory.fields.truth import grid, interpolate, synthetic_field, target_lattice
from info_theory.inference.noisy_se import cf_squared_exponential, fit_gp_hyperparameters
from info_theory.observations.surveys import regular_cell_indices
from info_theory.plotting.volume import format_title, interactive_volume_comparison_3d
from info_theory.result_io import save_npz
from info_theory.settings import Settings


# GP length-scale groups over the [x, y, z] input columns: one horizontal, one vertical.
GP_AXIS_GROUPS = ((0, 1), (2,))


def gp_posterior_mean_on_grid(X_obs, z_obs, X_grid, hyp, groups, chunk_size):
    """Posterior mean of the zero-mean SE GP (hyp = [sigma_f, l_1, ..., l_G, sigma_n]) at X_grid rows.

    Evaluated in chunks, so memory is O(N * chunk_size). fit_initial_gp would also build
    the full grid x grid posterior covariance, which is too large at 3-D sizes.
    """
    sigma_f, length_scales, sigma_n = hyp[0], hyp[1:-1], hyp[-1]
    K = cf_squared_exponential(X_obs, X_obs, sigma_f, length_scales, groups) + sigma_n ** 2 * np.eye(len(X_obs))
    alpha = scipy.linalg.cho_solve(scipy.linalg.cho_factor(K, lower=True), z_obs)
    mean = np.empty(len(X_grid))
    for start in range(0, len(X_grid), chunk_size):
        rows = slice(start, start + chunk_size)
        mean[rows] = cf_squared_exponential(X_obs, X_grid[rows], sigma_f, length_scales, groups).T @ alpha
    return mean


def main(output_directory=None, show=True):
    cfg = simulator_settings()
    (x, y, z), field = synthetic_field(cfg)
    dx, dy, dz = cfg.Lx / cfg.nx, cfg.Ly / cfg.ny, cfg.Lz / cfg.nz
    kappa = cfg.kappa_true * cfg.diffusion_on
    kappa_z = cfg.kappa_z_true * cfg.diffusion_on
    times = np.arange(0, cfg.T + cfg.dt / 2, cfg.save_interval)
    steps = np.rint(times / cfg.dt).astype(int)
    if not np.allclose(steps * cfg.dt, times):
        raise ValueError('Frame times must lie on the timestep grid.')
    frames = [field]
    for previous, current in zip(steps[:-1], steps[1:]):
        for _ in range(current - previous):
            field = step_advection_diffusion(field, cfg.ux_true, cfg.uy_true, kappa,
                                             dx, dy, cfg.dt, 0, kappa_z=kappa_z, dz=dz)
        frames.append(field)
    truth_frames = np.stack(frames, axis=-1)

    # Survey cells at evenly spaced x, y, and z indices.
    ix = regular_cell_indices(len(x), cfg.num_obs_t1_x)
    iy = regular_cell_indices(len(y), cfg.num_obs_t1_y)
    iz = regular_cell_indices(len(z), cfg.num_obs_t1_z)
    IY, IX, IZ = np.meshgrid(iy, ix, iz, indexing='ij')
    IY, IX, IZ = IY.ravel(), IX.ravel(), IZ.ravel()
    samples = np.column_stack([x[IX], y[IY], z[IZ]])
    grid_xyz = grid(x, y, z)
    settings = Settings()
    target_xyz = target_lattice((cfg.Lx, cfg.Ly, cfg.Lz), settings.target_grid_shape, settings.target_shift_cells)
    fits = []  # every GP fit made this session, in order

    # Survey and refit at the selected frame.
    def fit_gp(frame):
        truth = truth_frames[..., frame]
        # Keep each frame's survey paired across repeat fits.
        survey_step = int(round(times[frame] / cfg.dt))
        stream = np.random.default_rng([cfg.random_seed, 2, 3 * survey_step + 2])
        readings = truth[IY, IX, IZ] + np.sqrt(cfg.measurement_noise_variance) * stream.standard_normal(len(IY))
        hyp = fit_gp_hyperparameters(samples, readings, [cfg.sigma_f_0, cfg.l_0, cfg.l_z_0, cfg.sigma_n_0],
                                     cfg.gp_fit_display, cfg.gp_hyper_lb, cfg.gp_hyper_ub, groups=GP_AXIS_GROUPS)
        gp_mean = gp_posterior_mean_on_grid(samples, readings, grid_xyz, hyp, GP_AXIS_GROUPS,
                                            cfg.gp_chunk_size).reshape(truth.shape)
        target_mean = gp_posterior_mean_on_grid(samples, readings, target_xyz, hyp, GP_AXIS_GROUPS,
                                                cfg.gp_chunk_size)
        target_truth = interpolate((x, y, z), truth, target_xyz)
        target_mse = float(np.mean((target_mean - target_truth) ** 2))
        print(f"GP fit at t={times[frame]:g} s from {len(samples)} samples ({len(ix)} x {len(iy)} x {len(iz)}): "
              f"sigma_f={hyp[0]:.3g}, l={hyp[1]:.3g} m, l_z={hyp[2]:.3g} m, sigma_n={hyp[3]:.3g}; "
              f"target-grid MSE {target_mse:.4g}")
        fits.append(dict(time=times[frame], readings=readings, gp_mean=gp_mean, hyperparameters=hyp, target_mse=target_mse, rmse=np.sqrt(target_mse)))
        use_minutes = len(times) > 1 and times[1] - times[0] > 10  # the viewer's rule for its titles
        return gp_mean, samples, format_title('GP posterior mean (fitted)', times[frame], use_minutes)

    figure = interactive_volume_comparison_3d(
        x, y, z, truth_frames, times, cfg.c_limit, fit_gp, min_concentration=cfg.plot_min_concentration,
        name='3D ground truth vs GP')

    if output_directory is not None:
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_directory / 'truth_vs_gp_3d.png', dpi=120)
        save_npz(output_directory / 'results.npz', x=x, y=y, z=z, times=times,
                            truth_frames=truth_frames, samples=samples, gp_time=fits[0]['time'],
                            readings=fits[0]['readings'], gp_mean=fits[0]['gp_mean'],
                            hyperparameters=fits[0]['hyperparameters'], target_xyz=target_xyz, target_mse=fits[0]['target_mse'])
        print(f"Saved figure and results.npz to {output_directory}")
    if show:
        plt.show()
    else:
        plt.close('all')
    return dict(cfg=cfg, x=x, y=y, z=z, times=times, truth_frames=truth_frames, samples=samples,
                figure=figure, fits=fits)


def cli():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output-directory', help='save the PNG figure and results.npz here')
    parser.add_argument('--no-show', action='store_true', help='do not open the interactive window')
    arguments = parser.parse_args()
    if arguments.no_show:
        plt.switch_backend('Agg')
    main(arguments.output_directory, show=not arguments.no_show)


if __name__ == '__main__':
    cli()
