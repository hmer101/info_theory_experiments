"""Command-line entry point for the plume survey experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt

from info_theory.analysis.decisions import decisions
from info_theory.analysis.reporting import aggregate, print_comparison_tables, summarize_comparisons
from info_theory.evaluation.validation import matched_control
from info_theory.fields.settings import REFERENCE_TRUTH_SHAPES, simulator_settings
from info_theory.inference.priors import write_ensemble
from info_theory.inference.settings import COMPARISON_PRIOR_LABELS
from info_theory.plotting.figures import render_truth_gallery
from info_theory.plotting.regret_sequence import export_regret
from info_theory.result_io import arm_conditions, load_npz, read_json, read_json_field, save_json
from info_theory.settings import Settings
from info_theory.studies.experiment import cases, validate
from info_theory.studies.outputs import export_reference_example, export_sweep_truths, render, run_case
from info_theory.studies.paired_cohort import CohortSettings
from info_theory.studies.settings import RunSettings, SWEEP_CONDITIONS


def main(argv=None):
    parser = argparse.ArgumentParser(description='Compare three plume sensors at t = 0.')
    run = RunSettings()
    modes = ('pilot', 'sweep', 'cohort', 'matched', 'reopen')
    parser.add_argument('mode', nargs='?', default=run.mode, choices=modes)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--case', type=Path)
    parser.add_argument('--fit', default='All three')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args(argv)
    if args.mode not in modes:
        parser.error(f'Invalid RunSettings.mode. Choose from {", ".join(modes[:-1])}.')
    show = run.show_plots and not args.no_show
    if not show:
        matplotlib.use('Agg')
    if args.mode == 'reopen':
        if args.case is None:
            parser.error('reopen requires --case')
        with load_npz(args.case) as data:
            if 'gallery_labels' in data:
                render_truth_gallery(tuple(data[key] for key in 'xyz'), data['fields'],
                                     data['gallery_labels'].tolist(), args.output, show)
                if show:
                    plt.show()
                plt.close('all')
                return
        render(args.case, args.output, show, args.fit, show_plume=run.forecast_show_plume_region)
        return
    settings = Settings()
    package_dir = Path(__file__).resolve().parent
    source_dir = package_dir.parent
    project = source_dir.parent
    source_checkout = source_dir.name == 'src' and (project / 'pyproject.toml').is_file()
    base = project if source_checkout else Path.cwd().resolve()
    root = next((p for p in (base, *base.parents) if (p / '2_test_results').is_dir()), base)
    now = datetime.now(timezone.utc)
    output = args.output.resolve() if args.output else (
        root / '2_test_results' / f'info_theory_{now.date()}' / now.strftime('%H%M%S_%f'))
    if args.mode == 'cohort':
        cohort = CohortSettings()
        library = root / cohort.field_library
        command = [sys.executable, '-m', 'info_theory.studies.paired_cohort', str(library), str(output), '--fit', args.fit]
        if not show:
            command.append('--no-show')
        threads = str(cohort.blas_threads)
        env = dict(os.environ, OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
        if source_checkout:
            env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(source_dir), env.get('PYTHONPATH'))))
        subprocess.run(command, cwd=project if source_checkout else None, env=env, check=True)
        return
    if args.mode == 'matched':
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / 'manifest.json', dict(mode='matched', settings=asdict(settings)))
        result = matched_control(settings)
        save_json(output / 'matched_control.json', result)
        export_reference_example(output, settings, run, args.fit, show=show)
        save_json(output / 'completed.json', dict(cases=len(result), exit_status=0), indent=None)
        print(f'Matched GP control passed. Results in {output}')
        if show:
            plt.show()
            plt.close('all')
        return
    try:
        validate(settings, run)
    except ValueError as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=True)
    if {'ensemble', 'ensemble_hyperparameters'} & set(settings.comparison_priors):
        settings = replace(settings, prior_ensemble_library=str(write_ensemble(settings, output / 'prior_ensemble.npz')))
    manifest = output / 'manifest.json'
    config = dict(mode=args.mode, settings=json.loads(json.dumps(asdict(settings))), replicates=run.replicates,
                  camera=run.camera_kind, truth_shapes=list(run.truth_shapes), baseline_only=run.baseline_only,
                  save_camera_images=run.save_camera_images, paired_d0=True, sweep_conditions=list(run.sweep_conditions))
    config['simulator'] = json.loads(json.dumps(vars(simulator_settings()), default=lambda value: value.tolist()))
    previous = read_json(manifest)['config'] if manifest.exists() else None
    if previous:
        previous.setdefault('save_camera_images', False)
        previous.setdefault('sweep_conditions', list(SWEEP_CONDITIONS))
        previous['settings'].setdefault('target_jitter_fraction', 1e-9)
        previous['settings'].setdefault('initial_point_layout', 'uniform')
        previous['settings'].setdefault('initial_cast_readings_per_station', 8)
        previous.setdefault('simulator', config['simulator'])
        if previous['truth_shapes'] is None:
            previous['truth_shapes'] = list(REFERENCE_TRUTH_SHAPES)
    if previous:
        previous['settings'] = json.loads(json.dumps(asdict(Settings.from_snapshot(previous['settings']))))
    if previous and previous != config:
        parser.error('Existing output was created with a different configuration')
    if not manifest.exists():
        save_json(manifest, dict(config=config, command=sys.argv, python=sys.version, created=now.isoformat()))
        source = output / 'source'
        shutil.copytree(package_dir, source / 'src' / 'info_theory', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        if source_checkout:
            for name in ('run.py', 'pyproject.toml', 'README.md'):
                if (project / name).is_file():
                    shutil.copy2(project / name, source / name)

    def log(message):
        print(message, flush=True)
        with (output / 'run.log').open('a') as stream:
            stream.write(f'{datetime.now(timezone.utc).isoformat()} {message}\n')

    groups = {}
    tasks = {}
    truth_paths = {}
    for name, shape, replicate, layout, scenario in cases(
            args.mode, settings, run.replicates, run.truth_shapes, run.baseline_only, run.sweep_conditions):
        path = output / f'{name}.npz'
        group = name.rsplit('_', 1)[0] if args.mode == 'sweep' else 'reference'
        truth_paths.setdefault(shape, path)
        groups.setdefault(group, []).append(path)
        if path.exists():
            log(f'{name}: resume')
        else:
            reference_image = replicate == 0 and group in ('reference', 'reference_baseline')
            tasks[path] = ((scenario, shape, replicate, layout,
                            reference_image or run.save_camera_images, run.camera_kind), group)
    if run.workers == 1:
        for pending, parameters in tasks.items():
            log(f'{pending.stem}: run')
            elapsed = run_case(pending, *parameters)
            log(f'{pending.stem}: saved in {elapsed:.1f} s')
    elif tasks:
        log(f'Starting {len(tasks)} cases with {run.workers} workers')
        with ProcessPoolExecutor(max_workers=run.workers) as pool:
            futures = {pool.submit(run_case, pending, *params): pending for pending, params in tasks.items()}
            failures = []
            for future in as_completed(futures):
                name = futures[future].stem
                try:
                    log(f'{name}: saved in {future.result():.1f} s')
                except Exception as error:
                    failures.append(name)
                    log(f'{name}: failed with {type(error).__name__}: {error}')
            if failures:
                raise RuntimeError(f'Failed cases: {", ".join(failures)}')
    labels = [COMPARISON_PRIOR_LABELS[key][0] for key in settings.comparison_priors]
    summary = {}
    for name, paths in groups.items():
        arms = [(label, aggregate(paths, index)) for index, label in enumerate(labels)]
        per_replicate = []
        for saved in paths:
            with load_npz(saved) as record:
                per_replicate.append(read_json_field(record, 'decisions'))
        summary[name] = dict(bars=arms[0][1], arms=arms, decisions=decisions(arms[0][1]),
                             paired_decisions=per_replicate)
    save_json(output / 'summary.json', summary)
    paths = [path for paths in groups.values() for path in paths]
    trials = {label: [] for label in labels}
    for path in paths:
        with load_npz(path) as data:
            for label, rows in arm_conditions(data):
                trials.setdefault(label, []).append(rows)
    export_regret({label: records for label, records in trials.items() if records}, run.regret_region, output, show,
                  dict(zip(labels, settings.comparison_priors)))
    reports = []
    for index, key in enumerate(settings.comparison_priors):
        comparison_cases = []
        for path in paths:
            with load_npz(path) as data:
                comparison_cases.append((path.stem, path.stem.split('_', 1)[0], arm_conditions(data)[index][1]))
        report = summarize_comparisons(comparison_cases)
        reports.append(report)
        if report:
            save_json(output / f'survey_comparisons_{key}.json', report, allow_nan=False)
    print_comparison_tables(reports, output, settings.comparison_priors)
    for name, paths in groups.items():
        render(paths[0], output, args.mode == 'pilot' and show, args.fit, summary[name]['arms'],
               show_plume=run.forecast_show_plume_region)
    if args.mode == 'sweep':
        export_reference_example(output, settings, run, args.fit, groups.get('reference_baseline', [None])[0],
                                 summary.get('reference_baseline'), show=show)
        if len(truth_paths) > 1:
            export_sweep_truths(truth_paths, output, show)
    save_json(output / 'completed.json', dict(completed=datetime.now(timezone.utc).isoformat(),
              cases=sum(map(len, groups.values())), exit_status=0), indent=None)
    log(f'Completed. Results in {output}')
    if args.mode == 'sweep' and show:
        plt.show()
        plt.close('all')
