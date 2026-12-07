"""Compare paired surveys with whole-field bootstrap intervals on simulator fields."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from info_theory.analysis.reporting import FORECAST_PANELS, print_comparison_tables, summarize_comparisons
from info_theory.evaluation.cases import arm_settings, evaluate_case
from info_theory.fields.plume_fields import generate
from info_theory.fields.settings import PLUME_FAMILIES
from info_theory.inference.priors import write_ensemble
from info_theory.inference.settings import COMPARISON_PRIOR_LABELS
from info_theory.plotting.figures import forecast_comparison, render_truth_gallery, survey_comparison
from info_theory.plotting.regret_sequence import export_regret
from info_theory.result_io import load_npz, save_json
from info_theory.settings import Settings
from info_theory.studies.followup import FollowupSettings
from info_theory.studies.outputs import export_reference_example
from info_theory.studies.settings import RunSettings, overrides


@dataclass(frozen=True)
class CohortSettings:
    """Define the independent-field CI study and how it generates or selects simulator fields."""

    # Use a workspace-relative or absolute archive path. Use '' to generate fields for this run.
    field_library: str = ''
    # Select one or more simulator recipes supported by fields.plume_fields.
    families: tuple[str, ...] = PLUME_FAMILIES
    # Use the survey and target settings in Settings. False uses the lower-cost FollowupSettings resolution.
    use_pilot_resolution: bool = False

    # Number of distinct simulator fields scored per family. The gallery displays one from each family.
    fields_per_family: int = 48
    # Number of independent sensor-noise draws per field.
    repetitions: int = 3
    # Processes evaluating independent fields.
    workers: int = 3
    # BLAS threads per cohort process.
    blas_threads: int = 1
    # Seed for selecting library fields and resampling whole fields.
    seed: int = 781
    # Number of stratified draws for each percentile CI.
    bootstrap_draws: int = 2000


def score_field(task):
    settings, field, family, index, seed, settings_run, repetitions = task
    arms, hyperparameters = [], []
    for arm in settings.comparison_priors:
        cfg = replace(arm_settings(settings, arm), random_seed=seed)
        outcomes, fits = [], []
        for replicate in range(repetitions):
            result = evaluate_case(cfg, family, replicate, 'regular', camera_kind=settings_run.camera_kind,
                          target_only=True, field=field)
            outcomes.append(result.scores)
            fits.append([float(result.arrays['gp_configured_mean']), *result.arrays['gp_hyperparameters'].tolist()])
        arms.append(outcomes)
        hyperparameters.append(fits)
    return dict(family=family, field_index=index, simulator_seed=seed,
                plume_points=int(result.arrays['plume_target_mask'].sum()), arm_keys=list(settings.comparison_priors), arms=arms,
                gp_hyperparameters=hyperparameters)


def bootstrap_rows(fields, seed, draws):
    families = np.array([row['family'] for row in fields])
    rng = np.random.default_rng(seed)
    samples = []
    for family in np.unique(families):
        indexes = np.flatnonzero(families == family)
        samples.append(rng.choice(indexes, size=(draws, len(indexes))))
    selected = np.concatenate(samples, axis=1)
    metrics = {key for panel in FORECAST_PANELS for key in panel[:2]} | {'joint_log_density'}
    metrics |= {f'plume_{key}' for key in metrics}
    results = []
    for arm in range(len(fields[0]['arms'])):
        by_action = []
        for field in fields:
            records = {}
            for repeat in field['arms'][arm]:
                for row in repeat:
                    records.setdefault((row['panel'], row['label']), []).append(row)
            by_action.append(records)
        common = [key for key in by_action[0] if all(key in records for records in by_action)]
        rows = []
        for action in common:
            records_by_field = [group[action] for group in by_action]
            first = records_by_field[0][0]
            result = first.copy()
            for metric in metrics:
                if any(row.get(metric) is None for records in records_by_field for row in records):
                    continue
                field_means = np.array([np.mean([row[metric] for row in records]) for records in records_by_field])
                result[metric] = float(field_means.mean())
                result[f'{metric}_ci'] = np.quantile(field_means[selected].mean(axis=1), [.025, .975]).tolist()
            result['ci_scope'] = f'95% whole-field bootstrap CIs · {len(fields)} fields across {len(samples)} families'
            rows.append(result)
        results.append(rows)
    return results


def run(library, output, show=False, choice='All three', changes=None):
    suite, resolution, settings_run = CohortSettings(), FollowupSettings(), RunSettings()
    settings = Settings()
    if not suite.use_pilot_resolution:
        settings = replace(settings, surface_sample_spacing_m=resolution.reduced_surface_sample_spacing_m,
                           winch_depth_interval_m=resolution.reduced_winch_depth_interval_m,
                           target_grid_shape=resolution.reduced_target_grid_shape)
    # Explicit overrides win over the reduced cohort resolution.
    settings = replace(settings, **(changes or {}))
    if set(settings.comparison_priors) - set(COMPARISON_PRIOR_LABELS) or not settings.comparison_priors:
        raise ValueError(f'Set comparison_priors from {", ".join(COMPARISON_PRIOR_LABELS)}.')
    if 'd0_fit' in settings.comparison_priors and settings.initial_point_count < 1:
        raise ValueError("The 'd0_fit' prior needs at least one configured initial point.")
    if min(suite.fields_per_family, suite.repetitions, suite.workers, suite.blas_threads, suite.bootstrap_draws) < 1:
        raise ValueError('Cohort counts must be positive.')
    output.mkdir(parents=True, exist_ok=True)
    if not suite.families:
        raise ValueError('Choose at least one cohort family in CohortSettings.families.')
    if not library.is_file():
        print('Generating a simulator field library for this run.', flush=True)
        library = output / 'simulator_fields.npz'
        generate(settings, library, suite.fields_per_family, seed=suite.seed, selected=suite.families)
    with load_npz(library) as data:
        axes = tuple(data[key] for key in 'xyz')
        concentrations, families, seeds = data['fields'], data['family'], data['seeds']
    if {'ensemble', 'ensemble_hyperparameters'} & set(settings.comparison_priors):
        if set(settings.prior_ensemble_families) != set(suite.families):
            print('Warning: the prior ensemble families differ from the cohort families.', flush=True)
        prior_path = write_ensemble(settings, output / 'prior_ensemble.npz')
        settings = replace(settings, prior_ensemble_library=str(prior_path))
        with load_npz(prior_path) as data:
            if set(data['seeds'].tolist()) & set(seeds.tolist()):
                raise ValueError('The prior ensemble shares simulator seeds with the scored cohort.')
    expected = (settings.domain_width_m, settings.domain_width_m, settings.domain_depth_m)
    spans = tuple((axis[-1] - axis[0]) * len(axis) / (len(axis) - 1) for axis in axes)
    if not np.allclose(spans, expected):
        raise ValueError('Configured domain and simulator library extents differ.')
    rng = np.random.default_rng(suite.seed)
    indexes, representatives = [], {}
    if set(suite.families) - set(families):
        raise ValueError('The saved library lacks a configured cohort family. Set field_library to an empty string to generate it.')
    for name in suite.families:
        available = np.flatnonzero(families == name)
        sample = rng.choice(available, size=min(suite.fields_per_family, len(available)), replace=False)
        indexes.extend(sample)
        representatives[str(name)] = int(sample[0])
    positions = {int(index): i for i, index in enumerate(indexes, start=1)}
    example_index = int(indexes[0])
    example_label = f'{families[example_index].title()} · cohort field 1 of {len(indexes)}'
    tasks = [(settings, (axes, concentrations[i]), str(families[i]), int(i), int(seeds[i]), settings_run,
              suite.repetitions) for i in indexes]
    manifest = dict(library=str(library.resolve()), settings=asdict(settings), cohort=asdict(suite),
                    camera=settings_run.camera_kind, selected_fields=[int(i) for i in indexes],
                    gallery_fields=representatives, cohort_field_numbers=positions,
                    example_field=dict(library_index=example_index, cohort_number=1, noise_repeat=1))
    save_json(output / 'manifest.json', manifest)
    fields = []
    with ProcessPoolExecutor(max_workers=suite.workers) as pool:
        for result in pool.map(score_field, tasks):
            fields.append(result)
            number = positions[result['field_index']]
            print(f"Completed cohort field {number}/{len(indexes)} ({result['family']})", flush=True)
    save_json(output / 'field_scores.json', fields, indent=None)
    rows = bootstrap_rows(fields, suite.seed, suite.bootstrap_draws)
    save_json(output / 'bootstrap_summary.json', rows)
    example_settings = replace(settings, random_seed=int(seeds[example_index]))
    export_reference_example(output, example_settings, settings_run, choice, show=show,
                             field=(axes, concentrations[example_index]), label=example_label)
    if len(indexes) > 1:
        labels = [(name.title(), f'{name.title()} · cohort field {positions[index]} of {len(indexes)}')
                  for name, index in representatives.items()]
        render_truth_gallery(axes, concentrations[list(representatives.values())], labels,
                             output / 'truth_gallery', show)
    keys = settings.comparison_priors
    labels = [COMPARISON_PRIOR_LABELS[key][0] for key in keys]
    conditions = list(zip(labels, rows))
    chart = survey_comparison(conditions)
    for index, key in enumerate(keys):
        if len(keys) > 1:
            chart.select_survey_tab(index, draw=False)
        chart.savefig(output / f'survey_comparison_{key}.png', dpi=120)
    forecast_comparison(conditions, settings_run.forecast_show_plume_region).savefig(output / 'forecast_comparison.png', dpi=140)
    if len(keys) > 1:
        chart.select_survey_tab(0, draw=False)
    trials = {label: [rows for field in fields for rows in field['arms'][i]] for i, label in enumerate(labels)}
    export_regret(trials, settings_run.regret_region, output, show, dict(zip(labels, keys)))
    reports = [summarize_comparisons((f'{field["field_index"]}_{replicate}', field['family'], rows)
                                     for field in fields for replicate, rows in enumerate(field['arms'][arm]))
               for arm in range(len(keys))]
    print_comparison_tables(reports, output, keys)
    print(f'Completed. Results in {output}', flush=True)
    if show:
        plt.show()
    plt.close('all')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--fit', default='All three')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE',
                        help='Override Settings fields for this run, e.g. gp_prior=configured.')
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend('Agg')
    run(args.library, args.output, show=not args.no_show, choice=args.fit, changes=overrides(args.set))


if __name__ == '__main__':
    main()
