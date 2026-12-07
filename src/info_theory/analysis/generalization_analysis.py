"""Fit and evaluate sensor-gain predictors with whole plume families held out."""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from info_theory.analysis.pilot_forecast import spatial_forecast
from info_theory.result_io import load_npz, read_json_field, save_json, save_npz
from info_theory.settings import Settings


SENSORS = ('Surface', 'Winch', 'Camera')


def median_scale(samples):
    distances = cdist(samples, samples, metric='sqeuclidean')
    return max(float(np.median(distances)), 1e-12)


def kernel(pilot, features, train_pilot, train_features, scales):
    spatial_distance = cdist(pilot, train_pilot, metric='sqeuclidean') / scales[0]
    profile_distance = cdist(features, train_features, metric='sqeuclidean') / scales[1]
    return .45 * np.exp(-spatial_distance) + .35 * np.exp(-profile_distance) + .2 * np.exp(
        -2 * spatial_distance - 2 * profile_distance)


def train(pilot, features, gains, noise_sd):
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-10] = 1.
    profile = (features - center) / scale
    kernel_scales = np.array([median_scale(pilot), median_scale(profile)])
    train_kernel = kernel(pilot, profile, pilot, profile, kernel_scales)
    train_kernel.flat[::len(train_kernel) + 1] += .12
    historic = gains.mean(axis=0)
    weights = cho_solve(cho_factor(train_kernel), gains - historic)
    separation = cdist(pilot, pilot, metric='sqeuclidean')
    np.fill_diagonal(separation, np.inf)
    support_cutoff = np.quantile(separation.min(axis=1), .99)
    return dict(pilot=pilot, profile=profile, gains=gains, historic=historic, center=center, scale=scale,
                kernel_scales=kernel_scales, weights=weights, support_cutoff=support_cutoff, noise_sd=noise_sd)


def forecasts(model, pilot, features):
    profile = (features - model['center']) / model['scale']
    historic = np.broadcast_to(model['historic'], (len(pilot), len(SENSORS)))
    similarity = kernel(pilot, profile, model['pilot'], model['profile'], model['kernel_scales'])
    kridge = historic + similarity @ model['weights']
    spatial = spatial_forecast(pilot, model['pilot'], model['gains'], float(model['noise_sd']))
    support = cdist(pilot, model['pilot'], metric='sqeuclidean').min(axis=1) / model['support_cutoff']
    blend = (kridge + spatial) / 2
    shrinkage = 1 / np.maximum(1, support)[:, None]
    robust = historic + shrinkage * (blend - historic)
    return dict(historical=historic, spatial=spatial, kernel=kridge, blend=blend, robust=robust), support


def score_predictions(prediction, interval, actual, before, initial, repetitions):
    choices = prediction.argmax(axis=1)
    chosen = actual[np.arange(len(choices)), choices]
    true_best = actual.max(axis=1)
    regret = true_best - chosen
    pooled_by_truth = actual.reshape(-1, repetitions, len(SENSORS)).mean(axis=1)
    mean_best = np.repeat(pooled_by_truth.argmax(axis=1), repetitions)
    total = initial - before + chosen
    return dict(mae=float(np.abs(prediction - actual).mean()), regret=float(regret.mean()),
                winner=float(np.isclose(regret, 0).mean()), mean_winner=float((choices == mean_best).mean()),
                 gap_bias=float((prediction - actual).mean()),
                pilot_gain=float((initial - before).mean()), next_gain=float(chosen.mean()),
                total_gain=float(total.mean()), final_rmse=float((before - chosen).mean()),
                coverage=float((abs(prediction - actual) <= interval).mean()) if interval is not None else None,
                interval_half_width=float(np.mean(interval)) if interval is not None else None,
                choice_counts=np.bincount(choices, minlength=len(SENSORS)).tolist())


def extract(path):
    with load_npz(path) as data:
        return {key: data[key] for key in data.files}


def assess(record, mode, legacy, training_record=None):
    families, indexes = record['family'], record['index']
    readings, features, gains = (record[k] for k in ('pilot_readings', 'features', 'sensor_gains'))
    reference = record if training_record is None else training_record
    reference_readings, reference_features, reference_gains = (
        reference[k] for k in ('pilot_readings', 'features', 'sensor_gains'))
    if training_record is not None:
        assert np.array_equal(families, reference['family']) and np.array_equal(indexes, reference['index'])
    recorded_settings = read_json_field(reference, 'settings') if 'settings' in reference else {}
    noise_sd = Settings.from_snapshot(recorded_settings).d0_noise_sd
    repetitions = int(record['repetitions'])
    size = indexes.max() + 1
    training_end = int(size * .5)
    calibration_end = int(size * 2 / 3)
    summary, raw = {}, {}
    for family in dict.fromkeys(families):
        other = (families != family) if mode == 'held_family' else np.ones(len(families), dtype=bool)
        training = other & (indexes < training_end)
        calibration = other & (indexes >= training_end) & (indexes < calibration_end)
        test = (families == family) & (indexes >= calibration_end)
        assert not (training & calibration).any() and not (training & test).any()
        model = train(reference_readings[training], reference_features[training], reference_gains[training], noise_sd)
        calibrated, _ = forecasts(model, reference_readings[calibration], reference_features[calibration])
        intervals = {rule: np.quantile(abs(pred - reference_gains[calibration]), .95, axis=0, method='higher')
                     for rule, pred in calibrated.items()}
        estimated, support = forecasts(model, readings[test], features[test])
        for rule, key in [('gp', 'gp_gain'), ('eig', 'eig'), ('mpv', 'mpv_gain')]:
            estimated[rule] = np.broadcast_to(record[key], gains[test].shape)
        if legacy is not None:
            estimated['legacy_spatial'] = spatial_forecast(readings[test], legacy['training_readings'],
                                                           legacy['training_gains'], float(legacy['noise_sd']))
        cases = {}
        for name, forecast in estimated.items():
            result = score_predictions(forecast, intervals.get(name), gains[test], record['baseline_rmse'][test],
                                       record['prior_rmse'][test], repetitions)
            if name in ('eig', 'mpv'):
                result['mae'] = result['gap_bias'] = None
            cases[name] = result
        cases['oracle_gain'] = float(gains[test].max(axis=1).mean())
        cases['ood_flag_rate'] = float((support > 1).mean())
        cases['count_truths'] = int(test.sum()) // repetitions
        summary[family] = cases
        raw[f'{family}_index'] = indexes[test]
        raw[f'{family}_actual'] = gains[test]
        raw[f'{family}_support'] = support
        for name, forecast in estimated.items():
            raw[f'{family}_{name}'] = forecast
    return summary, raw


def analysis(output, legacy_dir):
    summary = {}
    for path in sorted(output.glob('*_planning.npz')) + sorted(output.glob('*_short.npz')) + sorted(output.glob('*_long.npz')):
        record = extract(path)
        condition = read_json_field(record, 'condition')
        legacy = None
        if condition['layout'] == 'halton' and condition['seed'] == 602 and condition['survey_density'] == 'full':
            model_path = legacy_dir / f"pilot_model_{condition['count']}.npz"
            if model_path.exists():
                candidate = extract(model_path)
                if np.allclose(candidate['pilot_xyz'], record['pilot_xyz']):
                    legacy = candidate
        results = {}
        validation = output / 'validation'
        validation.mkdir(exist_ok=True)
        options = [('held_family', None), ('seen_family', None)]
        if condition['stress'] != 'nominal':
            nominal_stem = path.stem.replace(condition['stress'], 'nominal')
            options.append(('nominal_transfer', extract(output / f'{nominal_stem}.npz')))
        for mode, training_record in options:
            results[mode], raw = assess(record, mode, legacy, training_record)
            save_npz(validation / f'{path.stem}_{mode}.npz', **raw)
        summary[path.stem] = dict(condition=condition, survey_counts=record['survey_counts'].tolist(),
                                  results=results, gp_gain=record['gp_gain'].tolist(),
                                  eig=record['eig'].tolist(), mpv_gain=record['mpv_gain'].tolist())
        save_json(output / 'generalization_metrics.json', summary)
        print(f'Validated {path.stem}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--legacy', type=Path, required=True)
    args = parser.parse_args()
    analysis(args.output, args.legacy)


if __name__ == '__main__':
    main()
