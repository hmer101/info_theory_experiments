"""Calibration and decision summaries for competing survey designs."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, t

from info_theory.result_io import arm_conditions, load_npz, read_json_field, save_json


WHOLE_SURVEYS = 'Whole surveys from the prior'
SINGLE_SENSORS = ('Surface', 'Winch', 'Camera')
DUAL_SENSORS = ('Surface + Winch', 'Camera + Surface', 'Camera + Winch')

FORECAST_PANELS = (
    ('predicted_posterior_variance', 'target_mse', 'Predicted mean posterior variance (concentration²)',
     'Realized target MSE (concentration²)', True),
    ('mse', 'observed_mse_gain', 'Predicted target MSE reduction (concentration²)',
     'Realized target MSE reduction (concentration²)', True),
    ('eig', 'joint_log_density_gain', 'EIG (nats)', 'Realized joint log-density gain (nats)', True),
)


def forecast_value(row, key):
    if key == 'target_mse':
        return target_mse(row)
    if key == 'predicted_posterior_variance':
        return predicted_variance(row)
    return row.get(key)


def comparison_groups(panel, rows):
    candidates = [row for row in rows if row.get('rankable', True)]
    if panel == WHOLE_SURVEYS:
        return {name: [row for row in candidates if row['label'] in labels]
                for name, labels in (('Single sensors', SINGLE_SENSORS), ('Two sensors', DUAL_SENSORS))}
    return {panel: candidates}


def target_mse(row):
    mse = row.get('target_mse')
    if mse is None and row.get('target_rmse') is not None:
        mse = row['target_rmse'] ** 2
    return mse


def predicted_variance(row):
    return row.get('predicted_posterior_variance', row.get('mean_posterior_variance'))


def decision_quality(candidates):
    outcomes = {'target_mse': [-target_mse(row) for row in candidates],
                'joint_log_density': [row['joint_log_density'] for row in candidates]}
    rules = {'eig': [row['eig'] for row in candidates],
             'mean_posterior_variance': [-predicted_variance(row) for row in candidates]}
    result = {}
    for objective, values in outcomes.items():
        actual = np.array(values)
        best, worst = actual.max(), actual.min()
        tied = np.isclose(actual, best, rtol=1e-10, atol=1e-12)
        flat = bool(tied.all())
        loss = best - actual
        regret = np.zeros(len(actual)) if flat else loss / (best - worst)
        result[objective] = {'all_candidates_tied': flat, 'rules': {
            'uniform_random': dict(normalized_regret=float(regret.mean()), absolute_regret=float(loss.mean()),
                                   top_choice_accuracy=float(tied.mean()),
                                   rank_spearman=None)}}
        for name, scores in rules.items():
            winners = np.isclose(scores, max(scores), rtol=1e-10, atol=1e-12)
            correlation = spearmanr(scores, actual).statistic if not flat and not winners.all() else None
            result[objective]['rules'][name] = dict(normalized_regret=float(regret[winners].mean()),
                                                    absolute_regret=float(loss[winners].mean()),
                                                    top_choice_accuracy=float(tied[winners].mean()),
                                                    rank_spearman=float(correlation) if correlation is not None else None)
    return result


def distribution(values):
    if not values:
        return None
    lo, median, hi = np.quantile(values, [.1, .5, .9])
    return dict(count=len(values), mean=float(np.mean(values)), minimum=float(np.min(values)),
                p10=float(lo), median=float(median), p90=float(hi), maximum=float(np.max(values)))


def summarize_comparisons(cases):
    buckets = defaultdict(list)
    calibration = defaultdict(lambda: defaultdict(list))
    for name, field, rows in cases:
        panels = defaultdict(list)
        for row in rows:
            panels[row['panel']].append(row)
        for panel, records in panels.items():
            for group, candidates in comparison_groups(panel, records).items():
                valid = [row for row in candidates if target_mse(row) is not None and predicted_variance(row) is not None
                         and row.get('joint_log_density') is not None]
                if len(valid) < 2:
                    continue
                decision = decision_quality(valid)
                for scope in ('all', field):
                    buckets[scope, group].append((name, decision))
                    for row in valid:
                        mpv = predicted_variance(row)
                        if mpv > 0:
                            calibration[scope, group]['target_mse_over_predicted_mpv'].append(target_mse(row) / mpv)
                        if row.get('joint_log_density_gain') is not None:
                            calibration[scope, group]['lpd_gain_minus_eig_nats'].append(
                                row['joint_log_density_gain'] - row['eig'])

    result = {}
    for (scope, group), trials in buckets.items():
        objectives = {}
        for objective in dict.fromkeys(key for _, trial in trials for key in trial):
            records = [trial[objective] for _, trial in trials if objective in trial]
            template = records[0]
            objectives[objective] = dict(decisions=len(records),
                                          all_candidates_tied=sum(record['all_candidates_tied'] for record in records),
                                          rules={})
            for rule, scores in template['rules'].items():
                objectives[objective]['rules'][rule] = {
                    key: distribution([record['rules'][rule][key] for record in records
                                       if record['rules'][rule][key] is not None])
                    for key in scores}
        result.setdefault(scope, {})[group] = dict(
            objectives=objectives, per_case={name: scores for name, scores in trials},
            calibration={key: distribution(values) for key, values in calibration[scope, group].items()})
    return result


def summarize_saved_cases(paths, score_key='scores'):
    cases = []
    for path in paths:
        with load_npz(path) as record:
            if score_key in record:
                cases.append((path.stem, path.stem.split('_', 1)[0], read_json_field(record, score_key)))
    return summarize_comparisons(cases)


def print_comparison_tables(reports, output, names=None):
    """Write the whole-target calibration and normalized-regret tables before showing plots.

    reports holds one summary per comparison prior; names labels them in the table headings.
    """
    names = list(names or [f'prior {i + 1}' for i in range(len(reports))])
    names = [name for name, report in zip(names, reports) if report]
    reports = [report for report in reports if report]
    if not reports:
        return
    arms = ' / '.join(names)

    def cell(path, precision=3):
        values = []
        for report in reports:
            value = report
            for key in path:
                value = value.get(key, {}) if isinstance(value, dict) else None
            values.append(f'{value:.{precision}f}' if isinstance(value, (int, float)) else '—')
        return ' / '.join(values)

    def table(headers, data):
        widths = [max(map(len, column)) for column in zip(headers, *data)]
        return [' | '.join(value.ljust(width) for value, width in zip(row, widths))
                for row in (headers, *data)]

    groups = ('Single sensors', 'Two sensors')
    ratio = 'target_mse_over_predicted_mpv'
    residual = 'lpd_gain_minus_eig_nats'
    scopes = sorted({key for report in reports for key in report} - {'all'}) + ['all']
    rows = []
    for scope in scopes:
        trials = [scope.title()]
        for metric in (ratio, residual):
            trials.extend(cell((scope, group, 'calibration', metric, 'median')) for group in groups)
        rows.append(trials)
    lines = [f'Calibration on the whole target grid (medians, {arms})',
             'MSE/variance aims for 1. LPD gain minus EIG aims for 0 nats. Negative residuals mean EIG overpredicted.',
             *table(('Truth or family', 'MSE/variance · single', 'MSE/variance · pair',
                     'LPD gain−EIG · single (nats)', 'LPD gain−EIG · pair (nats)'), rows), '']

    rows = []
    for group in groups:
        for objective, label in (('target_mse', 'MSE'), ('joint_log_density', 'LPD')):
            path = ('all', group, 'objectives', objective, 'rules')
            rows.append([group, label, *(cell((*path, rule, 'normalized_regret', 'mean'))
                          for rule in ('eig', 'mean_posterior_variance', 'uniform_random'))])
    lines.extend([f'Mean normalized regret on the whole target grid ({arms})',
                  '0 is best and 1 is worst. Each row compares single surveys or pairs from a common baseline.',
                  *table(('Candidates', 'Realized objective', 'Choose by EIG', 'Choose by variance', 'Uniform random'), rows)])
    text = '\n'.join(lines) + '\n'
    (output / 'comparison_tables.txt').write_text(text)
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = summarize_saved_cases(sorted(args.cases.glob('*.npz')))
    save_json(args.output, report, allow_nan=False)


def aggregate(paths, arm=0):
    """Mean score rows over saved cases for one comparison tab (index into settings.comparison_priors)."""
    buckets = {}
    for path in paths:
        with load_npz(path) as data:
            conditions = arm_conditions(data)
            if arm >= len(conditions):
                continue
            for row in conditions[arm][1]:
                row['target_mse'] = target_mse(row)
                buckets.setdefault((row['panel'], row['label']), []).append(row)
    metrics = {key for panel in FORECAST_PANELS for key in panel[:2]}
    metrics.add('joint_log_density')
    interval_keys = metrics | {f'plume_{key}' for key in metrics}
    rows = []
    for records in buckets.values():
        result = records[0].copy()
        for key, first in records[0].items():
            if not isinstance(first, (int, float)) or isinstance(first, bool):
                continue
            values = [r.get(key) for r in records]
            if any(value is None for value in values):
                continue
            result[key] = float(np.mean(values))
            if key in interval_keys and len(values) > 1:
                se = np.std(values, ddof=1) / np.sqrt(len(values))
                result[f'{key}_interval'] = float(t.ppf(.975, len(values) - 1) * se)
        result['replicates'] = len(records)
        rows.append(result)
    return rows


if __name__ == '__main__':
    main()
