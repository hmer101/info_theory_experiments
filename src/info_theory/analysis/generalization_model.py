"""Export a layout-specific sensor forecast and check it on independent plumes."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from info_theory.analysis.generalization_analysis import SENSORS, extract, forecasts, score_predictions, train
from info_theory.analysis.pilot_forecast import pilot_features, spatial_forecast
from info_theory.observations.surveys import Survey
from info_theory.result_io import read_json_field, save_json, save_npz
from info_theory.settings import Settings


@dataclass(frozen=True)
class ForecastSettings:
    """Select the algorithm exported as a reusable sensor-benefit forecast."""

    # Options: 'historical' averages training gains, 'spatial' uses similar pilot readings,
    # 'kernel' uses kernel ridge, 'blend' averages spatial and kernel forecasts.

    # 'robust' shrinks the blend toward historical gains for unfamiliar pilot readings.
    method: str = 'robust'


def export(record, method, path):
    indexes = record['index']
    train_mask = indexes < (indexes.max() + 1) // 2
    cal_mask = (indexes >= (indexes.max() + 1) // 2) & (indexes < (indexes.max() + 1) * 2 // 3)
    gains = record['sensor_gains']
    readings = record['pilot_readings']
    features = record['features']
    recorded_settings = read_json_field(record, 'settings') if 'settings' in record else {}
    noise_sd = Settings.from_snapshot(recorded_settings).d0_noise_sd
    depth = recorded_settings.get('domain_depth_m', 5.)
    model = train(readings[train_mask], features[train_mask], gains[train_mask], noise_sd)
    calibrated, support = forecasts(model, readings[cal_mask], features[cal_mask])
    guard_cutoff = np.quantile(support, .99, method='higher')
    half_width = np.quantile(abs(calibrated[method] - gains[cal_mask]), .95, axis=0, method='higher')
    save_npz(path, **model, method=method, pilot_xyz=record['pilot_xyz'],
                        target_xyz=record['target_xyz'], domain_depth_m=depth, sensor_order=SENSORS, half_width=half_width, guard_cutoff=guard_cutoff,
                        condition=record['condition'], survey_counts=record['survey_counts'])


def confirm(model, record, output, legacy=None):
    np.testing.assert_allclose(model['pilot_xyz'], record['pilot_xyz'])
    np.testing.assert_allclose(model['target_xyz'], record['target_xyz'])
    if model['condition'] != record['condition']:
        raise ValueError('Confirmation data must use the same layout, survey density and inference settings.')
    readings = record['pilot_readings']
    gains = record['sensor_gains']
    data = record['family']
    repetitions = int(record['repetitions'])
    estimated, support = forecasts(model, readings, record['features'])
    for name in ('gp_gain', 'mpv_gain', 'eig'):
        estimated[name] = np.broadcast_to(record[name], gains.shape)
    if legacy is not None and np.allclose(legacy['pilot_xyz'], record['pilot_xyz']):
        estimated['legacy_spatial'] = spatial_forecast(readings, legacy['training_readings'],
                                                       legacy['training_gains'], float(legacy['noise_sd']))
    method = model['method'].item()
    results = {}
    for family in np.unique(data):
        selected = data == family
        results[family] = {}
        for name, forecast in estimated.items():
            interval = model['half_width'] if name == method else None
            if name == 'legacy_spatial':
                interval = legacy['spatial_interval_half_width']
            score = score_predictions(forecast[selected], interval, gains[selected], record['baseline_rmse'][selected],
                                      record['prior_rmse'][selected], repetitions)
            if name in ('eig', 'mpv_gain'):
                score['mae'] = score['gap_bias'] = None
            results[family][name] = score
        accepted = selected & (support <= model.get('guard_cutoff', 1))
        results[family]['outside_rate'] = float((~accepted[selected]).mean())
        results[family]['old_outside_rate'] = float((support[selected] > 1).mean())
        choices = estimated[method][accepted].argmax(axis=1)
        best = gains[accepted].max(axis=1)
        chosen = gains[accepted][np.arange(len(choices)), choices]
        results[family]['accepted_winner'] = float(np.isclose(chosen, best).mean()) if len(choices) else None
    save_json(output, dict(method=method, survey_counts=model['survey_counts'].tolist(), families=results))
    save_npz(output.with_suffix('.npz'), **estimated, actual=gains, family=data,
                        index=record['index'], support=support)


def predict(model, path):
    readings = np.loadtxt(path, delimiter=',', ndmin=2)
    xyz = model['pilot_xyz']
    if (readings.shape != (len(xyz), 4) or not np.isfinite(readings).all()
            or not np.allclose(readings[:, :3], xyz, rtol=0, atol=1e-5)):
        raise ValueError('CSV must have x, y, z and concentration in the saved site order.')
    noise = float(model['noise_sd'])
    survey = Survey('Pilot', xyz, noise)
    values = readings[:, 3:]
    settings = Settings(domain_depth_m=float(model.get('domain_depth_m', 5.)), measurement_noise_variance_d0=noise**2)
    features = pilot_features(values, survey, settings)
    estimates, support = forecasts(model, values.T, features)
    method = model['method'].item()
    gain = estimates[method][0]
    outside = support[0] > model.get('guard_cutoff', 1)
    rows = {name: dict(rmse_gain=float(value), low=float(value - width), high=float(value + width))
            for name, value, width in zip(SENSORS, gain, model['half_width'])}
    return dict(method=method, recommended_sensor=None if outside else SENSORS[int(gain.argmax())],
                outside_simulated_pilot_range=bool(outside), estimates=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('export', 'confirm', 'predict'))
    parser.add_argument('model', type=Path)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--legacy', type=Path)
    args = parser.parse_args()
    if args.stage == 'export':
        export(extract(args.data), ForecastSettings().method, args.model)
    elif args.stage == 'confirm':
        if args.output is None:
            parser.error('confirm requires --output')
        legacy = extract(args.legacy) if args.legacy else None
        confirm(extract(args.model), extract(args.data), args.output, legacy)
    else:
        try:
            result = predict(extract(args.model), args.data)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
