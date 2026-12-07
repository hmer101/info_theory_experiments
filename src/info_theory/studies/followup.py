"""Paired GP calibration, camera controls and pilot-based sensor forecasts."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from info_theory.analysis.pilot_forecast import pilot_features, spatial_forecast
from info_theory.evaluation.cases import evaluate_case
from info_theory.evaluation.scores import Scorer, linear_models, target_factor
from info_theory.fields.truth import initial_field, targets
from info_theory.inference.gp import Belief, OutlineUpdate, Prior, fit, noise
from info_theory.observations.settings import DenseSurveySettings
from info_theory.observations.simulate import truth_values, weights
from info_theory.observations.surveys import Readings, Survey, boats, camera, pilot_sites
from info_theory.result_io import load_npz, read_json, save_json, save_npz
from info_theory.settings import Settings


@dataclass(frozen=True)
class FollowupSettings:
    """Choose the training library and survey density for the calibration and pilot forecast studies."""

    # 'brightness' uses continuous projected brightness. 'outline' uses binary threshold classifications.
    camera_kind: str = 'brightness'
    # 'single' generates single-peak plumes. 'mixed' adds compact, multi-peak and layered fields.
    training_library: str = 'single'
    # Seed for the initial point layout, chosen by Settings.initial_point_layout.
    pilot_layout_seed: int = 602
    # Initial reading counts for the brightness forecast study.
    brightness_pilot_counts: tuple[int, ...] = (0, 16, 64, 160)
    # Initial reading counts for the outline forecast study.
    outline_pilot_counts: tuple[int, ...] = (64, 160)
    # Use DenseSurveySettings instead of the reduced layouts below.
    full_survey: bool = False
    # Surface probe spacing in the reduced forecast study.
    reduced_surface_sample_spacing_m: float = 3
    # Vertical winch reading interval in the reduced forecast study.
    reduced_winch_depth_interval_m: float = .5
    # Target grid dimensions for the reduced forecast study.
    reduced_target_grid_shape: tuple[int, int, int] = (8, 8, 5)
    # Number of possible outlines simulated by the forecast.
    outline_predictive_draw_count: int = 32


def metrics(predicted, mse, gain, eig):
    """Input arrays have one sensor per column and one trial per row."""
    outcomes = {'mse': -mse, 'density_gain': gain}
    rules = {'eig': np.broadcast_to(eig, mse.shape), 'mpv': -np.broadcast_to(predicted, mse.shape)}
    results = {}
    for rule, score in rules.items():
        winner = score.argmax(axis=1)
        row = {}
        for name, outcome in outcomes.items():
            regret = outcome.max(axis=1) - outcome[np.arange(len(winner)), winner]
            correlations = [spearmanr(x, y).statistic for x, y in zip(score, outcome)
                            if np.ptp(x) and np.ptp(y)]
            row[name] = dict(accuracy=float(np.mean(np.isclose(regret, 0))), regret=float(regret.mean()),
                             mean_spearman=float(np.mean(correlations)) if correlations else None)
        results[rule] = row
    results['disagreement'] = float(np.mean(rules['eig'].argmax(axis=1) != rules['mpv'].argmax(axis=1)))
    return results


def linear_control(cfg, output):
    rng = np.random.default_rng(501)
    depths = np.linspace(-cfg.domain_depth_m, 0, 21)
    target = Survey('Target', targets(cfg), 0.)
    found = (*boats(cfg), camera(cfg, 'brightness'))
    prior = Prior(cfg, depths)
    jitter = 1e-9 * cfg.prior_configured_signal_sd**2
    before, models = linear_models(prior, found, target, [(0,), (1,), (2,)], jitter)
    designs = (target, *found)
    count = 2048
    white = rng.standard_normal((sum(len(s.xyz) for s in designs), count))
    obs_noise = np.sqrt(noise(found))[:, None] * rng.standard_normal((len(white)-len(target.xyz), count))
    settings = {
        'matched': cfg,
        'short_vertical': replace(cfg, prior_configured_vertical_length_scale_m=0.35),
        'long_vertical': replace(cfg, prior_configured_vertical_length_scale_m=1.8),
        'weak_signal': replace(cfg, prior_configured_signal_sd=0.35),
        'strong_signal': replace(cfg, prior_configured_signal_sd=1.8),
    }
    results = {}
    for name, truth_cfg in settings.items():
        truth_prior = Prior(truth_cfg, depths)
        draws = target_factor(truth_prior.cross(designs, designs), jitter) @ white
        truth, observations = draws[:len(target.xyz)], draws[len(target.xyz):] + obs_noise
        case_results = evaluate_linear(truth, observations, before, models, found)
        results[name] = case_results
    for name in ('stratified', 'reference', 'shallow', 'deep', 'narrow'):
        axes, field = initial_field(cfg, 'reference' if name == 'stratified' else name)
        if name == 'stratified':
            field = np.broadcast_to(1.5 * np.exp(-((axes[2] + 3) / .4)**2), field.shape)
        clean = truth_values(axes, field, designs, cfg)
        truth = np.broadcast_to(clean[0][:, None], (len(target.xyz), count))
        observations = np.concatenate(clean[1:])[:, None] + obs_noise
        structured_before, structured_models = linear_models(Prior(cfg, axes[2]), found, target,
                                                            [(0,), (1,), (2,)], jitter)
        results[name] = evaluate_linear(truth, observations, structured_before, structured_models, found)
    save_json(output / 'linear_controls.json', results)


def evaluate_linear(truth, observations, before, models, designs):
    before_z = solve_triangular(before, truth, lower=True)
    mse, gain, eig, mpv, calibration = [], [], [], [], {}
    boundaries = np.cumsum([0, *(len(s.xyz) for s in designs)])
    for i, (matrix, lower, variance, expected) in enumerate(models):
        error = truth - matrix @ observations[boundaries[i]:boundaries[i+1]]
        z = solve_triangular(lower, error, lower=True)
        mses = np.mean(error**2, axis=0)
        gains = expected + 0.5 * np.sum(before_z**2 - z**2, axis=0)
        covariance = lower @ lower.T
        spread = np.sqrt(2 * np.sum(covariance**2)) / len(variance)
        calibration[designs[i].name] = dict(
            eig=expected, mean_variance=float(variance.mean()), mean_mse=float(mses.mean()),
            mse_ratio=float(mses.mean() / variance.mean()), mse_sd=float(mses.std(ddof=1)),
            model_mse_sd=float(spread), log_gain_mean=float(gains.mean()),
            log_gain_error_mean=float((gains - expected).mean()), log_gain_error_sd=float(gains.std(ddof=1)),
            target_coverage=float(np.mean(abs(error) <= 1.96 * np.sqrt(variance[:, None]))))
        mse.append(mses)
        gain.append(gains)
        eig.append(expected)
        mpv.append(variance.mean())
    return dict(calibration=calibration, decisions=metrics(np.array(mpv), np.array(mse).T,
                                                           np.array(gain).T, np.array(eig)))


def camera_control(cfg, output):
    results = []
    cfg = replace(cfg, disabled_comparisons=(
        'Grid', 'All three', 'Surface + Winch', 'Camera + Surface', 'Camera + Winch',
        'After Camera + Surface/Add Winch', 'After Camera + Winch/Add Surface',
        'After Surface + Winch/Add Camera'))
    for shape in ('reference', 'shallow', 'deep', 'narrow'):
        for replicate in range(6):
            for grid in ((6, 6, 4), (12, 12, 8)):
                for jitter in (1e-9, 1e-6):
                    settings = replace(cfg, target_grid_shape=grid, target_jitter_fraction=jitter)
                    for kind in ('brightness', 'outline'):
                        data = evaluate_case(settings, shape, replicate, 'baseline', camera_kind=kind, target_only=True)
                        rows = data.scores
                        result = dict(shape=shape, replicate=replicate, grid=grid, jitter=jitter, camera=kind,
                                      scores=rows, decisions=data.decisions)
                        results.append(result)
            save_json(output / 'camera_stability.json', results)
            print(f'Camera checks completed for {shape} replicate {replicate}', flush=True)


def archived(path, output):
    rows = read_json(path)
    groups = {}
    for row in rows:
        groups.setdefault((row['case'], row['panel']), []).append(row)
    groups = [items for items in groups.values() if len(items) > 1]
    results = {}
    for panel in sorted({items[0]['panel'] for items in groups} | {'All'}):
        entries = [items for items in groups if items[0]['panel'] == panel or panel == 'All']
        individual = []
        for items in entries:
            keys = ('predicted_posterior_variance', 'observed_mse_gain', 'joint_log_density_gain', 'eig')
            mpv, mse_gain, lpd_gain, eig = (np.array([[row[key] for row in items]]) for key in keys)
            scores = metrics(mpv, -mse_gain, lpd_gain, eig)
            individual.append(dict(case=items[0]['case'], panel=items[0]['panel'], **scores))
        results[panel] = individual
    save_json(output / 'archive_decisions.json', results)


def synthetic_profiles(xyz, rng, width, count, library='single'):
    cx, cy = rng.uniform(.15 * width, .85 * width, (2, count))
    cz = rng.uniform(-4.3, -.6, count)
    horizontal = rng.uniform(2.5, 10, count)
    vertical = rng.uniform(.3, 1.05, count)
    amplitude = rng.uniform(.7, 3.5, count)
    points = xyz[:, :, None]
    radius = ((points[:, 0] - cx)**2 + (points[:, 1] - cy)**2) / horizontal**2
    field = amplitude * np.exp(-.5 * (radius + ((points[:, 2] - cz) / vertical)**2))
    if library == 'mixed':
        compact = rng.random(count) < .4
        compact_width = rng.uniform(.7, 3.5, count)
        compact_values = amplitude * np.exp(-.5 * (
            radius * (horizontal / compact_width)**2 + ((points[:, 2] - cz) / vertical)**2))
        field[:, compact] = compact_values[:, compact]
        second = rng.random(count) < .55
        offset = np.array([width * .18, width * -.21, -.6])
        shifted = points[:, :, 0] + offset
        field[:, second] += .75 * synthetic_profiles(shifted, rng, width, np.sum(second))
        layer = rng.random(count) < .5
        layer_depth = rng.uniform(-4.5, -.5, count)
        layer_strength = rng.uniform(.04, .9, count) * layer
        field += layer_strength * np.exp(-.5 * ((points[:, 2] - layer_depth) / .55)**2)
    return field


def pilot_control(cfg, output, suite):
    camera_kind, library = suite.camera_kind, suite.training_library
    axes, _ = initial_field(cfg, 'reference')
    target = Survey('Target', targets(cfg), 0.)
    surface, winch = boats(cfg)
    camera_survey = camera(cfg, camera_kind)
    result = {}
    counts = suite.brightness_pilot_counts if camera_kind == 'brightness' else suite.outline_pilot_counts
    for count in counts:
        rng = np.random.default_rng(635)
        points = pilot_sites(cfg, cfg.initial_point_layout, count, suite.pilot_layout_seed)
        if not count:
            points = np.zeros((1, 3))
        pilot = Survey('Pilot', points, cfg.d0_noise_sd)
        surveys = (pilot, surface, winch, camera_survey)
        prior = Prior(cfg, axes[2])
        choices = [(0,), (0, 1), (0, 2), (0, 3)] if count else [(), (1,), (2,), (3,)]
        linear_choices = choices[1:] if camera_kind == 'brightness' else choices[1:3]
        _, models = linear_models(prior, surveys, target, linear_choices, 1e-9)
        base_belief = Belief(prior)
        if count:
            _, baseline = linear_models(prior, surveys, target, choices[:1], 1e-9)
            base_gain = baseline[0][0]
        else:
            base_gain = np.zeros((len(target.xyz), 1))
        if count:
            from_readings = fit(base_belief, [Readings(pilot, np.zeros(count))])
        else:
            from_readings = base_belief
        scorer = Scorer(target.xyz, replace(cfg, rmse_predictive_draw_count=4096))
        scores = [scorer.score(from_readings, (survey,), rng) for survey in surveys[1:]]
        rmse_forecast = np.array([score.predicted_rmse_gain for score in scores])
        expected = np.array([score.mse for score in scores])
        eig = np.array([score.eig for score in scores])
        if camera_kind == 'outline':
            outline = OutlineUpdate(from_readings, camera_survey)
            cross = from_readings.cov((target,), (camera_survey,))
            camera_zero = outline.mean.copy()
            pilot_to_camera = cho_solve(from_readings.factor,
                                         prior.cross((pilot,), (camera_survey,))).T

        def outcomes(clean, replicates):
            measurements = [np.repeat(val, replicates, axis=1) for val in clean]
            for obs, survey in zip(measurements[1:], surveys):
                obs += rng.normal(0, survey.sd, obs.shape)
            truth, start, *readings = measurements
            baseline_mean = base_gain @ start
            baseline_rmse = np.sqrt(np.mean((truth - baseline_mean)**2, axis=0))
            gains = []
            for obs, model in zip(readings, models):
                values = np.vstack((start, obs)) if count else obs
                after = np.sqrt(np.mean((truth - model[0] @ values)**2, axis=0))
                gains.append(baseline_rmse - after)
            if camera_kind == 'outline':
                masks = readings[-1] >= cfg.camera_detection_threshold
                camera_means = camera_zero[:, None] + pilot_to_camera @ start
                camera_errors = []
                for i, mask in enumerate(masks.T):
                    outline.mean = camera_means[:, i]
                    pseudo, variance = outline.sites(mask)
                    covariance = outline.cov.copy()
                    covariance.flat[::len(covariance)+1] += variance
                    correction = cross @ cho_solve((target_factor(covariance, 0), True), pseudo - outline.mean)
                    camera_errors.append(np.sqrt(np.mean((truth[:, i] - baseline_mean[:, i] - correction)**2)))
                gains.append(baseline_rmse - camera_errors)
            features = pilot_features(start, pilot, cfg) if count else np.ones((len(start.T), 1))
            return features, np.column_stack(gains), start.T

        def batch(n, replicates, family='single'):
            xyz = np.concatenate([s.xyz for s in (target, *surveys[:-1])])
            camera_xyz = np.repeat(camera_survey.xyz, len(axes[2]), axis=0)
            camera_xyz[:, 2] = np.tile(axes[2], len(camera_survey.xyz))
            draws = synthetic_profiles(np.concatenate((xyz, camera_xyz)), rng, cfg.domain_width_m, n, family)
            sizes = np.cumsum([len(s.xyz) for s in (target, *surveys[:-1])])
            *values, brightness = np.split(draws, sizes)
            values.append(np.einsum('ijk,j->ik', brightness.reshape(len(camera_survey.xyz), len(axes[2]), n),
                                    weights(cfg, axes[2])))
            return outcomes(values, replicates)

        training, realized, training_readings = batch(1800, 1, library)
        scales = training.std(axis=0)
        scales[scales == 0] = 1.
        center = training.mean(axis=0)
        center[0] = 0.
        normalized = (training - center) / scales
        regularization = 15 * np.eye(normalized.shape[1])
        regularization[0, 0] = 0.
        coef = np.linalg.solve(normalized.T @ normalized + regularization, normalized.T @ realized)
        result[str(count)] = dict(
            pilot_xyz=pilot.xyz[:count].tolist(), feature_center=center.tolist(), feature_scale=scales.tolist(),
            coefficients=coef.tolist(), sensor_order=[s.name for s in surveys[1:]], tests={})
        tests = result[str(count)]['tests']
        evaluation_rng = np.random.default_rng(21717)
        training_rng, rng = rng, evaluation_rng
        sets = [('held_out_synthetic', batch(240, 8), 8),
                ('held_out_mixed', batch(240, 8, 'mixed'), 8)]
        for shape in ('reference', 'deep', 'shallow', 'narrow'):
            _, field = initial_field(cfg, shape)
            clean = [v[:, None] for v in truth_values(axes, field, (target, *surveys), cfg)]
            sets.append((shape, outcomes(clean, 128), 128))
        rng = training_rng

        def forecast(features, readings):
            historical = np.broadcast_to(realized.mean(axis=0), (len(features), 3))
            return {
                'historical_mean': historical,
                'gp_predicted_rmse': np.broadcast_to(rmse_forecast, historical.shape),
                'pilot_regression': ((features - center) / scales) @ coef,
                'spatial_pilot': spatial_forecast(readings, training_readings, realized, pilot.sd)
                if count else historical,
            }

        calibrating_features, calibrating_gains, calibrating_readings = batch(320, 1, library)
        interval_width = {
            key: np.quantile(np.abs(value - calibrating_gains), .95, axis=0, method='higher')
            for key, value in forecast(calibrating_features, calibrating_readings).items()}
        save_npz(output / f'pilot_model_{count}.npz', pilot_xyz=pilot.xyz[:count],
                            training_readings=training_readings, training_gains=realized,
                            center=center, scales=scales, coefficients=coef, noise_sd=pilot.sd,
                            camera_kind=camera_kind, sensor_order=[s.name for s in surveys[1:]],
                            spatial_interval_half_width=interval_width['spatial_pilot'])
        for name, (features, gains, readings), reps in sets:
            oracle = gains.reshape(-1, reps, 3).mean(axis=1)
            oracle_by_trial = np.repeat(oracle, reps, axis=0)
            predictions = forecast(features, readings)
            choices = {key: pred.argmax(axis=1) for key, pred in predictions.items()}
            choices.update(eig=np.full(len(gains), eig.argmax()), mpv=np.full(len(gains), expected.argmax()))
            tests[name] = {}
            for key, selection in choices.items():
                actual_regret = gains.max(axis=1) - gains[np.arange(len(gains)), selection]
                mean_regret = oracle_by_trial.max(axis=1) - oracle_by_trial[np.arange(len(gains)), selection]
                tests[name][key] = dict(
                    accuracy=float(np.mean(np.isclose(actual_regret, 0))), regret=float(actual_regret.mean()),
                    noise_average_accuracy=float(np.mean(np.isclose(mean_regret, 0))),
                    noise_average_regret=float(mean_regret.mean()),
                    mae=float(np.mean(abs(predictions[key] - gains))) if key in predictions else None,
                    coverage=float(np.mean(abs(predictions[key] - gains) <= interval_width[key]))
                    if key in predictions else None,
                    interval_half_width=float(interval_width[key].mean()) if key in predictions else None)
            tests[name]['oracle_mean_winner_margin'] = float(np.mean(np.diff(np.sort(oracle)[:, -2:], axis=1)))
            save_npz(output / f'pilot_{count}_{name}.npz', features=features, actual_gain=gains,
                                pilot_values=readings, **{f'forecast_{key}': val for key, val in predictions.items()})
        save_json(output / 'pilot_forecasts.json', result)
        print(f'Pilot check completed for {count} readings', flush=True)


def predict(model_path, readings_path):
    """Read CSV rows as x, y, z, concentration at the frozen pilot sites."""
    with load_npz(model_path) as model:
        xyz = model['pilot_xyz']
        support = None
        if len(xyz):
            if readings_path is None:
                raise ValueError('The saved model requires a pilot CSV.')
            observations = np.loadtxt(readings_path, delimiter=',', ndmin=2)
            if (observations.shape != (len(xyz), 4) or not np.isfinite(observations).all()
                    or not np.allclose(observations[:, :3], xyz, rtol=0, atol=1e-5)):
                raise ValueError('CSV rows must match the saved pilot x, y, z coordinates in order.')
            observed = observations[:, 3][None, :]
            library = model['training_readings']
            prediction = spatial_forecast(observed, library, model['training_gains'], float(model['noise_sd']))[0]
            within = cdist(library, library, metric='sqeuclidean')
            np.fill_diagonal(within, np.inf)
            closest = float(cdist(observed, library, metric='sqeuclidean').min())
            support = float(np.mean(within.min(axis=1) <= closest))
        else:
            prediction = model['training_gains'].mean(axis=0)
        half_widths = model['spatial_interval_half_width']
        estimates = {str(name): dict(rmse_gain=float(value), low=float(value - width), high=float(value + width))
                     for name, value, width in zip(model['sensor_order'], prediction, half_widths)}
        outside = support is not None and support >= .99
        recommended = None if outside else max(estimates, key=lambda name: estimates[name]['rmse_gain'])
        return dict(recommended_sensor=recommended, pilot_distance_percentile=support,
                    outside_simulated_pilot_range=outside, estimates=estimates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('linear', 'camera', 'pilot', 'archive', 'predict'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--readings', type=Path)
    args = parser.parse_args()
    if args.stage == 'predict':
        try:
            print(json.dumps(predict(args.output, args.readings), indent=2))
        except ValueError as error:
            parser.error(str(error))
        return
    if args.stage == 'archive' and args.archive is None:
        parser.error('archive requires --archive')
    args.output.mkdir(parents=True, exist_ok=True)
    suite = FollowupSettings()
    if suite.full_survey:
        survey_settings = asdict(DenseSurveySettings())
    else:
        survey_settings = dict(surface_sample_spacing_m=suite.reduced_surface_sample_spacing_m,
                               winch_depth_interval_m=suite.reduced_winch_depth_interval_m,
                               target_grid_shape=suite.reduced_target_grid_shape)
    cfg = replace(Settings(), outline_predictive_draw_count=suite.outline_predictive_draw_count, **survey_settings)
    save_json(args.output / f'{args.stage}_config.json', asdict(cfg))
    if args.stage == 'pilot':
        save_json(args.output / 'pilot_seeds.json', dict(layout=suite.pilot_layout_seed, simulation=635, evaluation=21717,
                                                           followup=asdict(suite), pilot_layout=cfg.initial_point_layout))
    if args.stage == 'archive':
        archived(args.archive, args.output)
    elif args.stage == 'pilot':
        pilot_control(cfg, args.output, suite)
    else:
        {'linear': linear_control, 'camera': camera_control}[args.stage](cfg, args.output)


if __name__ == '__main__':
    main()
