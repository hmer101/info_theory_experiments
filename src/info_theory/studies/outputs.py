"""Save experiment cases and render figures from saved results."""

import shutil
import time

import matplotlib.pyplot as plt

from info_theory.evaluation.cases import evaluate_comparison
from info_theory.plotting.figures import figures, render_truth_gallery
from info_theory.result_io import arm_conditions, load_npz, read_json, save_comparison, save_json


def run_case(path, parameters, group, field=None):
    started = time.monotonic()
    settings, *scenario = parameters
    results = evaluate_comparison(settings, *scenario, field=field)
    save_comparison(path, settings.comparison_priors, results, group)
    return time.monotonic() - started


def render(path, output, show, choice='All three', conditions=None, window_prefix=None, score_figures=True,
           show_plume=False):
    """Draw a saved case. conditions is [(tab label, score rows)], e.g. cohort means; default: the case's own."""
    with load_npz(path) as data:
        if conditions is None:
            summary = path.parent / 'summary.json'
            group = data['report_group'].item() if 'report_group' in data else None
            if group is not None and summary.exists():
                arms = read_json(summary).get(group, {}).get('arms')
                conditions = [tuple(arm) for arm in arms] if arms else None
        if conditions is None:
            conditions = arm_conditions(data)
        figs = figures(data, conditions, choice, interactive=show or window_prefix is not None,
                       score_figures=score_figures, show_plume=show_plume)
        keys = data['arm_keys'].tolist() if 'arm_keys' in data else [str(i) for i in range(len(conditions))]
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            for name, figure in figs.items():
                figure.savefig(output / f'{path.stem}_{name}.png', dpi=120)
                if name == 'truth_and_gp' and hasattr(figure, 'select_estimate_tab'):
                    figure.select_estimate_tab(1, draw=False)
                    figure.savefig(output / f'{path.stem}_truth_and_grid.png', dpi=120)
                    figure.select_estimate_tab(0, draw=False)
                if name == 'scores' and hasattr(figure, 'select_survey_tab'):
                    for index, key in enumerate(keys[1:], 1):
                        figure.select_survey_tab(index, draw=False)
                        figure.savefig(output / f'{path.stem}_scores_{key}.png', dpi=120)
                    figure.select_survey_tab(0, draw=False)
        if show:
            plt.show()
        for figure in figs.values():
            if window_prefix is not None:
                title = f'{window_prefix} · {figure.get_label()}'
                figure.set_label(title)
                figure.canvas.manager.set_window_title(title)
            else:
                plt.close(figure)


def export_reference_example(output, settings, run, choice='All three', saved=None, report=None, show=False,
                             field=None, label='Reference example'):
    """Save the complete simulator reference view separately from the study results."""
    folder = output / 'reference_example'
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / 'reference.npz'
    if saved is None:
        parameters = (settings, 'reference', 0, 'regular', True, run.camera_kind)
        run_case(destination, parameters, 'reference', field=field)
    else:
        shutil.copy2(saved, destination)
        if report is not None:
            with load_npz(destination) as data:
                group = data['report_group'].item()
            save_json(folder / 'summary.json', {group: report})
    scores = run.reference_score_figures
    render(destination, folder, False, choice, score_figures=scores, show_plume=run.forecast_show_plume_region)
    if show:
        render(destination, None, False, choice, window_prefix=label, score_figures=scores,
               show_plume=run.forecast_show_plume_region)


def export_sweep_truths(truth_paths, output, show):
    axes, fields, labels = None, [], []
    for shape, path in truth_paths.items():
        with load_npz(path) as data:
            if axes is None:
                axes = tuple(data[key] for key in 'xyz')
            fields.append(data['truth'])
        labels.append((shape.title(), f'{shape.title()} simulator truth'))
    render_truth_gallery(axes, fields, labels, output / 'truth_gallery', show)
