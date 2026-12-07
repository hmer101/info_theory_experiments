import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from info_theory.analysis.reporting import FORECAST_PANELS, forecast_value
from info_theory.inference.gp import Belief, Prior, held_out_probe_log_density
from info_theory.observations.surveys import Readings, Survey
from info_theory.result_io import load_npz, read_json_field, save_json
from info_theory.settings import Settings



SENSORS = ('Surface', 'Winch', 'Camera')
COLORS = dict(zip(SENSORS, ('#4587b8', '#dd8b42', '#399476')))


def baseline_probe_scores(data, settings, replicate):
    prior = Belief(Prior(settings, data['z']))
    rng_seed = [settings.random_seed, replicate, 125]
    panels = {'After Surface': ('Surface',), 'After Winch': ('Winch',),
              'After Camera + Surface': ('Surface',), 'After Camera + Winch': ('Winch',),
              'After Surface + Winch': ('Surface', 'Winch')}
    results = {}
    for panel, probes in panels.items():
        readings = [Readings(Survey(name, data[f'{name}_xyz'],
                                   np.sqrt(getattr(settings, f'measurement_noise_variance_{name.lower()}'))),
                             data[f'{name}_values']) for name in probes]
        results[panel] = held_out_probe_log_density(prior, readings, rng_seed)
    return results


def load_cases(folder):
    rows = []
    for path in sorted(folder.glob('*.npz')):
        with load_npz(path) as data:
            if 'scores' not in data:
                continue
            shape = path.stem.split('_', 1)[0]
            repeat = path.stem.rpartition('_')[2]
            replicate = int(repeat) if repeat.isdigit() else 0
            record = read_json_field(data, 'scores')
            if not record:
                continue
            if 'baseline_probe_log_density' not in record[0]:
                cfg = Settings.from_snapshot(read_json_field(data, 'settings'))
                probe_scores = baseline_probe_scores(data, cfg, replicate)
            else:
                probe_scores = {}
            counts = {sensor: len(data[f'{sensor}_values']) for sensor in SENSORS}
            for row in record:
                sensor = row['label'].removeprefix('Add ')
                is_single = row['panel'] == 'Whole surveys from the prior' and sensor in SENSORS
                if is_single or row['panel'].startswith('After '):
                    rows.append(dict(row, shape=shape, case=path.stem, sensor=sensor,
                                     eig_per_reading=row['eig'] / counts[sensor],
                                     mse_per_reading=row['mse'] / counts[sensor],
                                     reading_count=counts[sensor],
                                     baseline_probe_log_density=row.get('baseline_probe_log_density',
                                                                        probe_scores.get(row['panel']))))
    return rows


def correlation(a, b):
    return float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None


def decision_summary(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row['case'], row['panel']].append(row)
    wins, regrets, chance = [], [], []
    for candidates in groups.values():
        if len(candidates) < 2:
            continue
        best = max(row['rmse_gain'] for row in candidates)
        selected = max(candidates, key=lambda row: row[field])
        regrets.append(best - selected['rmse_gain'])
        wins.append(np.isclose(best, selected['rmse_gain']))
        chance.append(np.mean([np.isclose(best, row['rmse_gain']) for row in candidates]))
    return dict(decisions=len(wins), accuracy=float(np.mean(wins)) if wins else None,
                regret=float(np.mean(regrets)) if regrets else None,
                uniform_choice_accuracy=float(np.mean(chance)) if chance else None)


def transfer(rows, fields):
    available = [r for r in rows if all(r.get(key) is not None for key in fields)]
    results = []
    for shape in sorted({r['shape'] for r in available}):
        training = [r for r in available if r['shape'] != shape]
        testing = [r for r in available if r['shape'] == shape]
        if not training or not testing:
            continue
        panel_names = sorted({r['panel'] for r in training})[1:]
        def design(records):
            numeric = np.array([[np.log1p(max(r[k], 0)) if k in ('eig', 'mse') else r[k]
                                 for k in fields] for r in records])
            indicators = np.array([[r['sensor'] == sensor for sensor in SENSORS[1:]] for r in records])
            baseline_indicators = np.array([[r['panel'] == panel for panel in panel_names] for r in records])
            features = [np.ones(len(records)), indicators, baseline_indicators, numeric]
            if 'baseline_probe_log_density' in fields:
                features.append(indicators * numeric[:, [fields.index('baseline_probe_log_density')]])
            return np.column_stack(features)
        x = design(training)
        y = np.array([r['rmse_gain'] for r in training])
        coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
        actual = np.array([r['rmse_gain'] for r in testing])
        predicted = design(testing) @ coefficients
        results.append(dict(shape=shape, actions=len(actual), forecast_mae=float(np.mean(abs(predicted-actual)))))
    return results


def analyze(folder, output):
    rows = load_cases(folder)
    if not rows:
        raise RuntimeError(f'No scored cases in {folder}')
    probes = [r for r in rows if r.get('baseline_probe_log_density') is not None]
    keys = ('eig', 'expected_joint_log_density', 'mse', 'predicted_rmse_gain',
            'joint_log_density', 'joint_log_density_gain', 'eig_per_reading', 'mse_per_reading')
    result = dict(cases=len({r['case'] for r in rows}), actions=len(rows),
                  spearman={k: correlation([r[k] for r in rows], [r['rmse_gain'] for r in rows]) for k in keys},
                  choice={k: decision_summary(rows, k) for k in keys},
                  within_sensor={sensor: {k: correlation([r[k] for r in rows if r['sensor'] == sensor],
                                                         [r['rmse_gain'] for r in rows if r['sensor'] == sensor])
                                           for k in keys} for sensor in SENSORS},
                  held_out_plume_transfer={'+'.join(fields) or 'sensor_only': transfer(population, fields)
                                           for population, fields in ((rows, ()), (rows, ('eig',)),
                                                                       (rows, ('mse',)), (rows, ('predicted_rmse_gain',)),
                                                                       (rows, ('eig_per_reading',)),
                                                                       (probes, ('baseline_probe_log_density',)),
                                                                       (probes, ('eig', 'mse')),
                                                                       (probes, ('eig', 'mse', 'baseline_probe_log_density')))})
    calibration = {}
    for sensor in (*SENSORS, 'All sensors'):
        selected = [r for r in rows if r['sensor'] == sensor or sensor == 'All sensors']
        if not selected:
            continue
        scores = {}
        for predicted, realized in (('eig', 'joint_log_density_gain'),
                                    ('mse', 'observed_mse_gain'),
                                    ('predicted_rmse_gain', 'rmse_gain')):
            predicted_values = np.array([r[predicted] for r in selected])
            realized_values = np.array([r[realized] for r in selected])
            scores[predicted] = dict(predicted_mean=float(predicted_values.mean()),
                                     realized_mean=float(realized_values.mean()),
                                     bias=float((predicted_values - realized_values).mean()),
                                     rank_correlation=correlation(predicted_values, realized_values))
        scores['rmse_interval_coverage'] = float(np.mean([
            r['rmse_predictive_low'] <= r['rmse_gain'] <= r['rmse_predictive_high'] for r in selected]))
        calibration[sensor] = scores
    result['same_unit_calibration'] = calibration
    result['by_shape'] = {shape: {k: decision_summary([r for r in rows if r['shape'] == shape], k)
                                   for k in keys}
                          for shape in sorted({r['shape'] for r in rows})}
    guided = []
    for saved in sorted(folder.glob('*.npz')):
        with load_npz(saved) as data:
            if 'scores' not in data:
                continue
            guided_rows = [r for r in read_json_field(data, 'scores')
                           if r['panel'] == 'Boat actions after observing the mask']
        if len(guided_rows) == 2:
            ordinary, targeted = guided_rows
            guided.append(dict(case=saved.stem, rmse_delta=ordinary['target_rmse'] - targeted['target_rmse'],
                               eig_delta=targeted['eig'] - ordinary['eig'],
                               log_density_delta=targeted['joint_log_density'] - ordinary['joint_log_density']))
    if guided:
        result['guided'] = dict(feasible=len(guided), cases=result['cases'],
                                mean_target_rmse_advantage=float(np.mean([r['rmse_delta'] for r in guided])),
                                guided_rmse_wins=sum(r['rmse_delta'] > 0 for r in guided),
                                higher_eig_for_guided=sum(r['eig_delta'] > 0 for r in guided))
        save_json(output / 'guided_actions.json', guided)
    save_json(output / 'predictor_summary.json', result)
    save_json(output / 'marginal_actions.json', rows, indent=None)
    groups = defaultdict(list)
    for row in rows:
        condition = row['case'].rsplit('_', 1)[0]
        groups[condition, row['panel'], row['sensor']].append(row)
    metrics = ('eig', 'joint_log_density_gain', 'mse', 'observed_mse_gain',
               'predicted_rmse_gain', 'rmse_gain', 'mean_posterior_variance')
    grouped = []
    for (condition, panel, sensor), records in groups.items():
        stats = {}
        for metric in metrics:
            values = [row[metric] for row in records]
            stats[metric] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1))
                                 if len(values) > 1 else None)
        grouped.append(dict(condition=condition, panel=panel, sensor=sensor, replicates=len(records), metrics=stats))
    save_json(output / 'grouped_metrics.json', grouped)
    figures, axes = plt.subplots(1, len(FORECAST_PANELS), figsize=(14, 5), layout='constrained')
    for ax, (x, y, xlabel, ylabel, identity) in zip(axes.flat, FORECAST_PANELS):
        for sensor in SENSORS:
            by_shape = defaultdict(list)
            for row in rows:
                if row['sensor'] != sensor:
                    continue
                pair = (forecast_value(row, x), forecast_value(row, y))
                if None not in pair:
                    by_shape[row['shape']].append(pair)
            if not by_shape:
                continue
            points = np.concatenate(list(by_shape.values()))
            ax.scatter(*points.T, s=10, alpha=.18, color=COLORS[sensor])
            shape_means = np.array([np.mean(values, axis=0) for values in by_shape.values()])
            ax.scatter(*shape_means.T, marker='D', s=38, edgecolors='black', linewidths=.5,
                       color=COLORS[sensor], label=sensor)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if identity:
            limits = [min(*ax.get_xlim(), *ax.get_ylim()), max(*ax.get_xlim(), *ax.get_ylim())]
            ax.plot(limits, limits, '--', color='0.55', linewidth=.8)
    axes[0].legend(title='Diamonds show plume means')
    figures.savefig(output / 'predictor_calibration.png', dpi=140)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.switch_backend('Agg')
    analyze(args.source, args.output)


if __name__ == '__main__':
    main()
