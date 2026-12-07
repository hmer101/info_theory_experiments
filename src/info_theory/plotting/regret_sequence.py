"""Step-by-step survey selection and paired regret, normalized and in objective units."""

from collections import Counter

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from info_theory.analysis.reporting import SINGLE_SENSORS, WHOLE_SURVEYS, forecast_value
from info_theory.plotting.figures import tab_strip
from info_theory.result_io import save_json


PAIR_PANELS = {
    frozenset(('Surface', 'Winch')): 'After Surface + Winch',
    frozenset(('Camera', 'Surface')): 'After Camera + Surface',
    frozenset(('Camera', 'Winch')): 'After Camera + Winch',
}
OBJECTIVES = (
    ('Target MSE', 'predicted_posterior_variance', 'target_mse', -1),
    ('Joint log density', 'eig', 'joint_log_density_gain', 1),
)


def sequence(rows, forecast, realized, direction, oracle=False):
    """Choose one measurement survey at a time and score against the same current baseline."""
    history = []
    while len(history) < len(SINGLE_SENSORS):
        sensors = [step['sensor'] for step in history]
        panel = WHOLE_SURVEYS if not sensors else f'After {sensors[0]}' if len(sensors) == 1 else PAIR_PANELS[frozenset(sensors)]
        candidates = []
        for row in rows:
            sensor = row['label'].removeprefix('Add ')
            if row['panel'] != panel or not row.get('rankable', True) or sensor not in SINGLE_SENSORS or sensor in sensors:
                continue
            prediction, outcome = forecast_value(row, forecast), forecast_value(row, realized)
            if prediction is not None and outcome is not None:
                candidates.append((sensor, direction * prediction, direction * outcome))
        if not candidates:
            break
        sensor, _, reality = max(candidates, key=lambda item: item[2 if oracle else 1])
        values = [item[2] for item in candidates]
        best, worst = max(values), min(values)
        regret = 0. if np.isclose(best, worst, rtol=1e-10, atol=1e-12) else (best - reality) / (best - worst)
        # Unnormalized regret and option spread are in objective units (concentration² or nats).
        history.append(dict(sensor=sensor, normalized_regret=float(regret), regret=float(best - reality),
                            spread=float(best - worst), options=len(values)))
    return history


def describe_sequence(paths):
    complete = [tuple(step['sensor'] for step in path) for path in paths if len(path) == len(SINGLE_SENSORS)]
    if not complete:
        return 'Unavailable'
    steps, count = Counter(complete).most_common(1)[0]
    share = f' ({count / len(complete):.0%} of complete trials)' if count < len(complete) else ''
    return ' → '.join(steps) + share


def regret_boxplots(arms, region):
    prefix = 'plume_' if region == 'plume' else ''
    report = {}
    for label, trials in arms.items():
        results = []
        for title, forecast, realized, direction in OBJECTIVES:
            paths = [sequence(rows, forecast, prefix + realized, direction) for rows in trials]
            hindsight = [sequence(rows, forecast, prefix + realized, direction, oracle=True) for rows in trials]
            if any(paths):
                results.append(dict(title=title, chosen_paths=paths, hindsight_paths=hindsight))
        if results:
            report[label] = results
    if not report:
        return None, report
    units = {'Target MSE': ('MSE regret (concentration²)', 'MSE'), 'Joint log density': ('LPD regret (nats)', 'LPD')}
    # Raw-regret y-range per tab and objective; 'match axes' uses the largest across tabs.
    own_top = {(label, result['title']): max((step['regret'] for path in result['chosen_paths'] for step in path),
                                             default=0.) for label, results in report.items() for result in results}
    raw_top = {}
    for (_, title), top in own_top.items():
        raw_top[title] = max(raw_top.get(title, 0.), top)
    state = {'arm': 0, 'matched': True}
    fig = plt.figure(num='Measurement survey selection regret', figsize=(11, 11), layout='constrained')
    heading_rows = int(len(report) > 1)
    layout = fig.add_gridspec(2 + heading_rows, 2, height_ratios=[.13] * heading_rows + [1, 1])
    axes = [[fig.add_subplot(layout[heading_rows + row, i]) for i in range(2)] for row in range(2)]
    fig.suptitle(f'Regret by selection step · {"plume region" if prefix else "whole target grid"}\n'
                 'Top: normalized by the best−worst option spread. Bottom: unnormalized'
                 + (' (same y-range for every tab while "match axes" is ticked).' if len(report) > 1 else '.'))
    mean_color, median_color = '#345d7a', '#d46b12'
    fig.legend(handles=[Line2D([], [], marker='^', color=mean_color, linestyle='none', label='Mean'),
                        Line2D([], [], color=median_color, label='Median')],
               loc='outside lower center', ncols=2)
    buttons = []

    def boxes_for(ax, paths, key):
        boxes, positions, captions, means = [], [], [], []
        for k in range(3):
            steps = [path[k] for path in paths if len(path) > k]
            if not steps:
                continue
            counts = Counter(step['sensor'] for step in steps)
            names = '\n'.join(f'{sensor} {count/len(steps):.0%}' for sensor, count in counts.most_common())
            captions.append(f'Step {k + 1}\n{names}')
            positions.append(k + 1)
            boxes.append([step[key] for step in steps])
            means.append(dict(step=k + 1, counts=counts, steps=steps))
        ax.boxplot(boxes, positions=positions, showmeans=True, patch_artist=True,
                   boxprops={'facecolor': '#c4d9e9'},
                   meanprops={'markerfacecolor': mean_color, 'markeredgecolor': mean_color},
                   medianprops={'color': median_color})
        ax.set(xticks=positions, xticklabels=captions)
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(axis='y', alpha=.2)
        return means

    def select_arm(index, draw=True):
        state['arm'] = index
        label = list(report)[index]
        for ax in (*axes[0], *axes[1]):
            ax.clear()
        rules = {'Target MSE': (0, 'Lowest predicted variance'), 'Joint log density': (1, 'Highest EIG')}
        for result in report[label]:
            column, rule = rules[result['title']]
            paths = result['chosen_paths']
            ylabel, short = units[result['title']]
            top, bottom = axes[0][column], axes[1][column]
            means = boxes_for(top, paths, 'normalized_regret')
            top.set(title=f'{result["title"]} · {rule}', ylabel=f'Normalized {short} regret', ylim=(-.07, 1.07))
            boxes_for(bottom, paths, 'regret')
            top_value = raw_top[result['title']] if state['matched'] else own_top[label, result['title']]
            limit = 1.1 * top_value or 1.
            bottom.set(ylabel=ylabel, ylim=(-.05 * limit, limit),
                       xlabel='Most common hindsight sequence\n' + describe_sequence(result['hindsight_paths']))
            result['steps'] = []
            for entry in means:
                mean = {key: float(np.mean([step[key] for step in entry['steps']]))
                        for key in ('normalized_regret', 'regret', 'spread')}
                bottom.annotate(f'mean {mean["regret"]:.2g}\nspread {mean["spread"]:.2g}', (entry['step'], .97),
                                xycoords=('data', 'axes fraction'), ha='center', va='top', fontsize=7)
                result['steps'].append({'step': entry['step'], 'mean_normalized_regret': mean['normalized_regret'],
                                        'mean_regret': mean['regret'], 'mean_option_spread': mean['spread'],
                                        'trials': len(entry['steps']), 'selected_sensors': dict(entry['counts'])})
        for k, button in enumerate(buttons):
            button.color = '.79' if k == index else '.94'
            button.ax.set_facecolor(button.color)
        if draw:
            fig.canvas.draw_idle()

    def match_axes(matched):
        state['matched'] = matched
        select_arm(state['arm'])

    if heading_rows:
        buttons.extend(tab_strip(fig, layout[0, :], list(report), match_axes, width=40))
        for i, button in enumerate(buttons):
            button.on_clicked(lambda _, index=i: select_arm(index))
    fig.regret_tabs = buttons
    fig.select_regret_arm = select_arm
    select_arm(0, draw=False)
    return fig, report


def export_regret(arms, region, output, show, suffixes=None):
    """Save one regret figure per tab; suffixes maps tab label to file-name suffix (default: tab number)."""
    fig, report = regret_boxplots(arms, region)
    if fig is None:
        return
    for i, label in enumerate(report):
        fig.select_regret_arm(i, draw=False)
        suffix = (suffixes or {}).get(label, str(i + 1))
        fig.savefig(output / f'measurement_survey_regret_{suffix}.png', dpi=140)
    save_json(output / 'measurement_survey_regret.json', report)
    fig.select_regret_arm(0, draw=False)
    if not show:
        plt.close(fig)
