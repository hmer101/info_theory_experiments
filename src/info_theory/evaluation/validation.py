import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from info_theory.evaluation.scores import Scorer, factor_logdet, rmse_draws, target_factor
from info_theory.fields.truth import initial_field, interpolate, targets
from info_theory.inference.gp import Belief, Prior, fit, noise
from info_theory.inference.noisy_se import fit_gp_hyperparameters
from info_theory.inference.priors import kernel, with_kernel
from info_theory.observations.simulate import observe
from info_theory.observations.surveys import Readings, Survey, boats, camera
from info_theory.result_io import save_json
from info_theory.settings import Settings


def matched_control(settings):
    cfg = replace(settings, domain_width_m=15, surface_sample_spacing_m=3, winch_station_spacing_m=5,
                  winch_depth_interval_m=.5, camera_detection_spacing_m=3, target_grid_shape=(5, 5, 4),
                  rmse_predictive_draw_count=4096)
    axes, _ = initial_field(cfg, 'reference')
    base = Belief(Prior(cfg, axes[2]))
    scorer = Scorer(targets(cfg), cfg)
    readings = (*boats(cfg), camera(cfg, 'brightness'))
    rng = np.random.default_rng(710)
    train = Readings(readings[0], rng.normal(0, readings[0].sd, len(readings[0].xyz)))
    results = []
    for baseline, actions in ((base, readings), (fit(base, [train]), readings[1:])):
        C = baseline.cov(scorer.target, scorer.target)
        before = target_factor(C, scorer.jitter)
        for action in actions:
            design = (action,)
            system = baseline.cov(design, design)
            system.flat[::len(system)+1] += noise(design)
            cross = solve_triangular(target_factor(system, 0), baseline.cov(design, scorer.target), lower=True)
            posterior = target_factor(C - cross.T @ cross, scorer.jitter)
            count = 4096
            innovations = rng.standard_normal((len(cross), count))
            post_noise = rng.standard_normal((len(C), count))
            after_error = posterior @ post_noise
            before_error = after_error + cross.T @ innovations
            whitened = solve_triangular(before, before_error, lower=True)
            log_gain = .5 * (factor_logdet(before) - factor_logdet(posterior)
                             + np.sum(whitened**2 - post_noise**2, axis=0))
            mse_after = np.mean(after_error**2, axis=0)
            mse_gain = np.mean(before_error**2, axis=0) - mse_after
            gains = rmse_draws(before_error, after_error)
            forecast = scorer.score(baseline, design, rng)
            variance = float(np.trace(C - cross.T @ cross) / len(C))
            for values, expected in ((log_gain, forecast.eig), (mse_after, variance), (mse_gain, forecast.mse)):
                assert abs(values.mean() - expected) < 5 * values.std(ddof=1) / np.sqrt(len(values))
            coverage = np.mean((gains >= forecast.rmse_predictive_low) & (gains <= forecast.rmse_predictive_high))
            assert .91 < coverage < .98
            results.append(dict(baseline='prior' if baseline is base else 'surface', sensor=action.name,
                                predicted_eig=forecast.eig, mean_log_gain=float(log_gain.mean()),
                                log_gain_se=float(log_gain.std(ddof=1) / np.sqrt(count)),
                                predicted_mse_gain=forecast.mse, mean_mse_gain=float(mse_gain.mean()),
                                predicted_mse_after=variance, mean_mse_after=float(mse_after.mean()),
                                predicted_rmse_gain=forecast.predicted_rmse_gain,
                                mean_rmse_gain=float(gains.mean()), coverage=float(coverage)))
    return results


def refit_control(settings):
    results = []
    for shape in ('reference', 'shallow', 'deep', 'narrow'):
        axes, truth = initial_field(settings, shape)
        for replicate in range(3):
            rng = np.random.default_rng([settings.random_seed, replicate, 945])
            xyz = rng.uniform([0, 0, -settings.domain_depth_m],
                              [settings.domain_width_m, settings.domain_width_m, 0], (160, 3))
            train = observe(axes, truth, Survey('Training', xyz[:112], settings.d0_noise_sd), settings, rng)
            held = observe(axes, truth, Survey('Held out', xyz[112:], settings.d0_noise_sd), settings, rng)
            fitted = fit_gp_hyperparameters(train.survey.xyz, train.values,
                                           [*kernel(settings), settings.d0_noise_sd],
                                           lb=[.03, .4, .12, .03], ub=[5, 30, 5, .5],
                                           groups=((0, 1), (2,)))
            tuned = replace(with_kernel(settings, *fitted[:3]), measurement_noise_variance_d0=fitted[3]**2)
            entries = {}
            actual = interpolate(axes, truth, held.survey.xyz)
            for name, cfg in (('planning', settings), ('refit', tuned)):
                training = Readings(replace(train.survey, sd=cfg.d0_noise_sd), train.values)
                belief = fit(Belief(Prior(cfg, axes[2])), [training])
                mean = belief.mean((held.survey,))
                sd = np.sqrt(belief.diagonal(held.survey) + settings.d0_noise_sd**2)
                z = (held.values - mean) / sd
                scorer = Scorer(targets(cfg), cfg)
                actions = [dict(sensor=s.name, **vars(scorer.score(belief, (s,), rng)))
                           for s in (*boats(cfg), camera(cfg, 'brightness'))]
                entries[name] = dict(rmse=float(np.sqrt(np.mean((mean - actual)**2))),
                                     z_mean=float(z.mean()), z_sd=float(z.std(ddof=1)),
                                     z_coverage=float(np.mean(abs(z) <= 1.96)), forecasts=actions,
                                     parameters=[*kernel(cfg), cfg.d0_noise_sd])
            results.append(dict(shape=shape, replicate=replicate, **entries))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('matched', 'refit'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    control = matched_control if args.mode == 'matched' else refit_control
    save_json(args.output, control(Settings()))


if __name__ == '__main__':
    main()
