import math

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
import numpy as np

from info_theory.analysis.reporting import (
    FORECAST_PANELS, WHOLE_SURVEYS, comparison_groups, forecast_value, target_mse,
)
from info_theory.inference.settings import COMPARISON_PRIOR_LABELS
from info_theory.observations.simulate import render_image
from info_theory.plotting.volume import interactive_volume_comparison_3d
from info_theory.result_io import COMBINATION_NAMES, arm_suffix, read_json_field, save_npz
from info_theory.settings import Settings

# Every 3-D concentration plot uses one style: cells below the threshold are hidden, and at most
# PLOT_MAX_POINTS of the rest are drawn, thinned evenly so the plume looks the same in each figure.
PLOT_MIN_CONCENTRATION, PLOT_MAX_POINTS, PLOT_MARKER_SIZE, PLOT_MARKER_ALPHA = .15, 6500, 7, .8


def visible_cells(values, threshold, limit=PLOT_MAX_POINTS):
    """Flat indices of cells at or above threshold, evenly thinned to at most limit, always keeping the peak."""
    values = np.asarray(values).ravel()
    visible = np.flatnonzero(values >= threshold)
    if len(visible) > limit:
        visible = np.unique(np.r_[visible[np.linspace(0, len(visible) - 1, limit - 1, dtype=int)], values.argmax()])
    return visible


def tab_strip(figure, spec, labels, on_match, width=60):
    """Tab buttons across spec, plus a 'match axes' checkbox (ticked) at the right end.

    on_match(checked) is called when the box is toggled; the buttons are returned unconnected.
    """
    strip = spec.subgridspec(1, len(labels) + 1, wspace=.02, width_ratios=[1] * len(labels) + [.35])
    buttons = []
    for i, label in enumerate(labels):
        button = Button(figure.add_subplot(strip[0, i]), wrap_label(label, width), color='.94', hovercolor='.85')
        button.label.set_fontsize(8)
        buttons.append(button)
    box_ax = figure.add_subplot(strip[0, -1])
    box_ax.set_axis_off()
    match = CheckButtons(box_ax, ['match axes'], [True])
    match.labels[0].set_fontsize(9)
    match.on_clicked(lambda _: on_match(match.get_status()[0]))
    figure.match_axes = match
    return buttons


def figures(data, conditions, choice, interactive=False, score_figures=True, show_plume=False):
    rows = conditions[0][1] if conditions else []
    axes = tuple(data[k] for k in ('x', 'y', 'z'))
    full_axes = axes
    field = data['truth']
    if choice not in data:
        available = data['available_fits']
        choice = available[-1] if len(available) else 'Initial baseline'
    estimate = data[choice] if choice in data else field
    initial_samples = data['Initial_points_xyz'] if 'Initial_points_xyz' in data else None
    measurement_fit = lambda _: (estimate, initial_samples, f'{choice} posterior mean (t = 0)')
    estimate_tabs = None
    limit = max(float(field.max()), float(estimate.max()), 1e-12)
    if 'Grid' in data and choice != 'Grid':
        grid_estimate = data['Grid']
        grid_points = data['Grid_xyz']
        grid_row = next((row for row in rows if row['panel'] == WHOLE_SURVEYS and row['label'] == 'Grid'), None)
        error = target_mse(grid_row) if grid_row is not None else None
        grid_title = f'Grid probe fit ({len(grid_points)} readings)'
        if error is not None:
            grid_title += f' · target MSE {error:.3g}'
        estimate_tabs = {'Measurement fit': measurement_fit,
                         'Grid probe fit': lambda _: (grid_estimate, grid_points, grid_title)}
        limit = max(limit, float(grid_estimate.max()))
    figure = interactive_volume_comparison_3d(
        *axes, field[..., None], [0], [0, limit], measurement_fit, estimate_tabs=estimate_tabs,
        min_concentration=PLOT_MIN_CONCENTRATION, name='Plume truth and reconstruction', max_points=PLOT_MAX_POINTS,
        marker_alpha=PLOT_MARKER_ALPHA, marker_size=PLOT_MARKER_SIZE)
    results = {'truth_and_gp': figure}
    settings = read_json_field(data, 'settings')
    camera_image = data.get('camera_image')
    if camera_image is None and 'camera_detection_threshold' in settings:
        camera_image = render_image(full_axes, field, Settings.from_snapshot(settings))
    size = float(data['size'])
    depth_m = float(data['depth'])
    prefix_pairs = [('sensors', ('Surface', 'Winch'))]
    if 'Guided_S_xyz' in data:
        prefix_pairs.append(('guided_sensors', ('Guided_S', 'Guided_W')))
    readings = np.concatenate([data[f'{prefix}_values'] for _, pair in prefix_pairs for prefix in pair])
    norm = Normalize(readings.min(), readings.max())
    for key, pair in prefix_pairs:
        sensors = plt.figure(num='Guided sensor readings' if key == 'guided_sensors' else 'Sensor readings',
                             figsize=(14, 5), layout='constrained')
        results[key] = sensors
        panels = []
        for index, (prefix, label) in enumerate(zip(pair, ('Surface', 'Winch'))):
            ax = sensors.add_subplot(1, 3, index + 1, projection='3d')
            panels.append(ax)
            pts = data[f'{prefix}_xyz']
            points = ax.scatter(*pts.T, c=data[f'{prefix}_values'], norm=norm, s=6)
            ax.set(title=label, xlabel='x (m)', ylabel='y (m)', zlabel='z (m)',
                   xlim=(0, size), ylim=(0, size), zlim=(-depth_m, 0))
        sensors.colorbar(points, ax=panels, shrink=.6, label='Concentration')
        ax = sensors.add_subplot(133)
        vals = data['Camera_values']
        n = math.isqrt(len(vals))
        extent = (0, size, 0, size)
        if data['camera_kind'].item() == 'outline':
            mask = vals.reshape(n, n)
            ax.set_xlim(0, size)
            ax.set_ylim(0, size)
            if key == 'guided_sensors':
                ax.imshow(mask, origin='lower', extent=extent, cmap='Blues', alpha=.6,
                          interpolation='nearest', vmin=0, vmax=1)
            if camera_image is not None and 'camera_detection_threshold' in settings:
                threshold = (settings['camera_brightness_offset'] + settings['camera_brightness_gain']
                             * settings['camera_detection_threshold'])
                if camera_image.min() < threshold < camera_image.max():
                    ax.contour(camera_image, levels=[threshold], origin='lower', extent=extent,
                               colors='black', linewidths=1)
                ax.set_title('Outline and guided tiles' if key == 'guided_sensors' else 'Simulated brightness outline')
            else:
                ax.set_title('Observed tiles' if key == 'guided_sensors' else 'Projected outline unavailable')
        else:
            pic = ax.imshow(vals.reshape(n, n), extent=extent, origin='lower', cmap='magma')
            sensors.colorbar(pic, ax=ax, shrink=.6, label='Projected brightness')
        if 'camera_observed_image' in data:
            ax.contour(data['camera_observed_image'], levels=[0], origin='lower', extent=extent,
                       colors='#bf5617', linewidths=.9)
            ax.set_title('Ideal outline (black) and noisy outline (orange)')
        ax.set(xlabel='x (m)', ylabel='y (m)')
    fits = [name for name in COMBINATION_NAMES if name in data]
    # One side per comparison prior (run.run_case), each fitted to the same sensor readings.
    keys = data['arm_keys'].tolist() if 'arm_keys' in data else ['']
    sources = []
    for index, key in enumerate(keys):
        if not fits or not all(name + arm_suffix(index, key) in data for name in fits):
            continue
        title = COMPARISON_PRIOR_LABELS[key][1] if key in COMPARISON_PRIOR_LABELS else ''
        detail = ''
        if key in ('ensemble_hyperparameters', 'configured', 'd0_fit'):
            mean, sd, horizontal, vertical = data['arm_hyperparameters'][index]
            detail = f'mean {mean:.2f}, SD {sd:.2f}, lengths {horizontal:.1f} m / {vertical:.2f} m'
            if key == 'd0_fit':
                detail += '\ninitial survey for hyperparameter tuning only'
        sources.append((title, detail, arm_suffix(index, key)))
    compare = len(sources) > 1
    combinations = plt.figure(num='Sensor combination fits', layout='constrained',
                              figsize=(24, 4.6 * len(sources)) if compare else (13, 8))
    xyz = np.meshgrid(*axes)
    fit_values = {name + suffix: data[name + suffix] for name in fits for _, _, suffix in sources}
    scale = Normalize(0, max([field.max(), *(values.max() for values in fit_values.values())]))
    panels = []
    def draw_fit(ax, name, title=None):
        vals = fit_values[name]
        visible = visible_cells(vals, PLOT_MIN_CONCENTRATION)
        dots = ax.scatter(*(coord.ravel()[visible] for coord in xyz), c=vals.ravel()[visible], norm=scale,
                          s=PLOT_MARKER_SIZE, alpha=PLOT_MARKER_ALPHA)
        ax.set(title=title or name, xlabel='x (m)', ylabel='y (m)', zlabel='z (m)', xlim=(0, size),
               ylim=(0, size), zlim=(-depth_m, 0))
        ax.set_box_aspect((size, size, 4 * depth_m))
        return dots

    def source_title(index, name):
        heading, detail, _ = sources[index]
        return '\n'.join(part for part in (heading, name, detail) if part)

    if fits and interactive:
        layout = combinations.add_gridspec(3, len(sources) + 1, width_ratios=(5,) * len(sources) + (1,),
                                           height_ratios=(2, 1, 2))
        fit_axes = [combinations.add_subplot(layout[:, i], projection='3d') for i in range(len(sources))]
        for i, ax in enumerate(fit_axes):
            dots = draw_fit(ax, fits[0] + sources[i][2], source_title(i, fits[0]))
        selector = RadioButtons(combinations.add_subplot(layout[1, -1]), fits)
        for label in selector.labels:
            label.set_fontsize(9)
        def select_fit(name):
            for i, ax in enumerate(fit_axes):
                view = ax.elev, ax.azim
                ax.clear()
                draw_fit(ax, name + sources[i][2], source_title(i, name))
                ax.view_init(*view)
            combinations.canvas.draw_idle()
        selector.on_clicked(select_fit)
        combinations.fit_selector = selector
        panels.extend(fit_axes)
    elif fits:
        groups = combinations.subfigures(len(sources), 1) if compare else [combinations]
        groups = np.atleast_1d(groups)
        for group, (heading, detail, suffix) in zip(groups, sources):
            if compare:
                group.suptitle(heading + (f' · {detail}' if detail else '').replace('\n', ' · '),
                               fontsize=12, fontweight='bold')
            grid_shape = (1, 6) if compare else (2, 3)
            for index, name in enumerate(fits):
                ax = group.add_subplot(*grid_shape, index + 1, projection='3d')
                panels.append(ax)
                dots = draw_fit(ax, name + suffix, name)
        if compare:
            # Colorbars cannot span subfigures; every side shares one scale, so one is enough.
            panels = [ax for ax in panels if ax.get_figure() is groups[-1]]
    if fits:
        panels[0].get_figure().colorbar(dots, ax=panels, shrink=.7, label='Posterior mean concentration')
        results['combinations'] = combinations
    else:
        plt.close(combinations)

    if 'target_posterior_sd' in data:
        names = list(data['target_posterior_fit_names'])
        index = names.index(choice) if choice in names else 0
        fit_name = names[index]
        shape = tuple(settings['target_grid_shape'])
        xy = tuple(np.unique(data['target_xyz'][:, i]) for i in (0, 1))
        depths = np.unique(data['target_xyz'][:, 2])
        has_slider = interactive and len(depths) > 1
        uncertainty = plt.figure(num='Reconstruction and uncertainty by depth', figsize=(10, 5),
                                 layout='constrained')
        layout = uncertainty.add_gridspec(2 if has_slider else 1, 2,
                                          height_ratios=(1, .08) if has_slider else None)
        variables = ('target_posterior_mean', 'target_posterior_sd')
        titles = ('Posterior mean', 'Posterior standard deviation')
        layers = [data[key][index].reshape(shape[1], shape[0], shape[2]) for key in variables]
        images = []
        for col, (values, title) in enumerate(zip(layers, titles)):
            ax = uncertainty.add_subplot(layout[0, col])
            minimum = min(0, float(values.min()))
            maximum = max(minimum + 1e-12, float(values.max()))
            picture = ax.pcolormesh(*xy, values[:, :, 0], shading='nearest', vmin=minimum, vmax=maximum)
            ax.set(title=title, xlabel='x (m)', ylabel='y (m)', aspect='equal')
            uncertainty.colorbar(picture, ax=ax, label=f'{title} (concentration units)')
            images.append(picture)

        def depth_title(z):
            uncertainty.suptitle(f'{fit_name} at z = {z:.2f} m')

        depth_title(depths[0])
        if has_slider:
            slider = Slider(uncertainty.add_subplot(layout[1, :]), 'z (m)', depths[0], depths[-1],
                            valinit=depths[0], valstep=depths, valfmt='%.2f')

            def show_depth(z):
                layer = int(np.argmin(abs(depths - z)))
                for picture, values in zip(images, layers):
                    picture.set_array(values[:, :, layer].ravel())
                depth_title(z)
                uncertainty.canvas.draw_idle()

            slider.on_changed(show_depth)
            uncertainty.depth_slider = slider
        results['deep_uncertainty'] = uncertainty

    if score_figures and conditions and any(rows for _, rows in conditions):
        results['scores'] = survey_comparison(conditions)
        results['improvement'] = forecast_comparison(conditions, show_plume)
    return results


def truth_gallery(axes, fields, labels):
    """Show one rotatable field at a time with a shared concentration scale."""
    fields = np.asarray(fields)
    scale = Normalize(0, max(1e-12, float(fields.max())))
    x, y, z = axes
    xyz = np.meshgrid(x, y, z)
    gallery = plt.figure(num='Ground truth gallery', figsize=(12, 7), layout='constrained')
    layout = gallery.add_gridspec(2, len(labels), height_ratios=(.09, 1))
    ax = gallery.add_subplot(layout[1, :], projection='3d')
    span = [max(float(np.ptp(axis)), 1e-12) for axis in axes]
    ax.set(xlabel='x (m)', ylabel='y (m)', zlabel='z (m)')
    ax.set_box_aspect((span[0], span[1], 4 * span[2]))
    points = ax.scatter([], [], [], c=[], norm=scale, s=PLOT_MARKER_SIZE, alpha=PLOT_MARKER_ALPHA)
    gallery.colorbar(points, ax=ax, shrink=.7, panchor=False, label='Concentration')
    buttons = []
    for i, (label, _) in enumerate(labels):
        button_ax = gallery.add_subplot(layout[0, i])
        buttons.append(Button(button_ax, label, color='.94', hovercolor='.85'))

    def select_truth(index, draw=True):
        values = fields[index].ravel()
        visible = visible_cells(values, min(PLOT_MIN_CONCENTRATION, PLOT_MIN_CONCENTRATION * values.max()))
        positions = [axis.ravel()[visible] for axis in xyz]
        points.set_offsets(np.column_stack(positions[:2]))
        points.set_3d_properties(positions[2], zdir='z')
        points.set_array(values[visible])
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(z[0], z[-1]),
               title=labels[index][1])
        for i, button in enumerate(buttons):
            button.color = '.78' if i == index else '.94'
            button.ax.set_facecolor(button.color)
        if draw:
            gallery.canvas.draw_idle()

    for i, button in enumerate(buttons):
        button.on_clicked(lambda _, index=i: select_truth(index))
    gallery.truth_tabs = buttons
    gallery.select_truth_tab = select_truth
    select_truth(0, draw=False)
    return gallery


def render_truth_gallery(axes, fields, labels, output, show):
    gallery = truth_gallery(axes, fields, labels)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        save_npz(output / 'truth_gallery.npz', x=axes[0], y=axes[1], z=axes[2],
                            fields=fields, gallery_labels=labels)
        for index, (label, _) in enumerate(labels):
            gallery.select_truth_tab(index, draw=False)
            name = ''.join(char.lower() if char.isalnum() else '_' for char in label)
            gallery.savefig(output / f'{index + 1:02d}_{name}.png', dpi=120)
        gallery.select_truth_tab(0, draw=False)
    if not show:
        plt.close(gallery)
    return gallery

def score_interval(row, key):
    value = forecast_value(row, key)
    if value is None:
        return 0, 0
    if f'{key}_ci' in row:
        lower, upper = row[f'{key}_ci']
        return max(value - lower, 0), max(upper - value, 0)
    error = row.get(f'{key}_interval', 0)
    return error, error


def wrap_label(text, width):
    """Break a long tab label onto lines of at most about width characters."""
    lines, line = [], ''
    for word in text.split():
        if line and len(line) + len(word) >= width:
            lines.append(line)
            line = word
        else:
            line = f'{line} {word}'.strip()
    return '\n'.join(lines + [line])


def survey_comparison(conditions):
    metrics = (
        ('predicted_posterior_variance', 'Predicted mean posterior variance\n(target grid, concentration²)', '#399476', -1),
        ('target_mse', 'Target-grid MSE\n(concentration²)', '#4587b8', -1),
        ('eig', 'EIG (nats)', '#dd8b42', 1),
        ('joint_log_density', 'Joint log density (nats)', '#7666ab', 1),
    )
    panels = list(dict.fromkeys(row['panel'] for _, rows in conditions for row in rows))
    chart = plt.figure(figsize=(17, 2.7 * len(panels)), num='Survey comparison', layout='constrained')
    tab_height = int(len(conditions) > 1)
    layout = chart.add_gridspec(len(panels) + tab_height, 5, width_ratios=(1, 1, .07, 1, 1),
                                height_ratios=[.22] * tab_height + [1] * len(panels))
    divider = chart.add_subplot(layout[tab_height:, 2])
    divider.axvline(.5, color='.65', linewidth=1)
    divider.set_axis_off()
    tabs = []
    paired_axes = {}
    for title, rows in conditions:
        groups = {panel: [row for row in rows if row['panel'] == panel] for panel in panels}
        tab_axes = []
        for row_index, (panel, records) in enumerate(groups.items()):
            if not records:
                continue
            xs = np.arange(len(records))
            by_label = {row['label']: index for index, row in enumerate(records)}
            competitors = [[by_label[row['label']] for row in candidates]
                           for candidates in comparison_groups(panel, records).values() if len(candidates) > 1]
            for col, (key, label, color, direction) in zip((0, 1, 3, 4), metrics):
                ax = chart.add_subplot(layout[row_index + tab_height, col])
                tab_axes.append(ax)
                paired_axes.setdefault((row_index, col), []).append(ax)
                values = np.array([forecast_value(row, key) for row in records], dtype=float)
                errors = np.column_stack([score_interval(row, key) for row in records])
                bars = ax.bar(xs, values, color=color, yerr=errors, capsize=2)
                for group in competitors:
                    eligible = [i for i in group if np.isfinite(values[i])]
                    if eligible:
                        best = max(direction * values[i] for i in eligible)
                        for i in eligible:
                            if np.isclose(direction * values[i], best, rtol=1e-10, atol=1e-12):
                                bars[i].set_edgecolor('black')
                                bars[i].set_linewidth(2)
                ax.margins(y=.22)
                ax.bar_label(bars, fmt='%.3g', fontsize=7, padding=2)
                ax.set(xticks=xs, xticklabels=[r['label'] for r in records], ylabel=label)
                ax.tick_params(axis='x', labelsize=7, rotation=20 if len(records) > 4 else 0)
                if col == 0:
                    ax.set_title('Measurement surveys' if panel == WHOLE_SURVEYS else panel, fontsize=10)
        tabs.append(tab_axes)
    # Each panel's own limits, and limits shared by the same metric and row across tabs.
    own_limits = {ax: ax.get_ylim() for same_metric in paired_axes.values() for ax in same_metric}
    shared_limits = {}
    for same_metric in paired_axes.values():
        shared = (min(own_limits[ax][0] for ax in same_metric), max(own_limits[ax][1] for ax in same_metric))
        shared_limits.update(dict.fromkeys(same_metric, shared))

    def match_axes(matched, draw=True):
        for ax, limits in (shared_limits if matched else own_limits).items():
            ax.set_ylim(*limits)
        if draw:
            chart.canvas.draw_idle()

    match_axes(True, draw=False)

    max_reps = max(row.get('replicates', 1) for _, rows in conditions for row in rows)
    interval_label = next((row['ci_scope'] for _, rows in conditions for row in rows if 'ci_scope' in row), None)
    if interval_label is None:
        interval_label = f'95% CIs from noise repeats on one fixed truth per condition (up to {max_reps})' if max_reps > 1 else 'Single noise realization'
    chart.legend(handles=[Patch(facecolor='white', edgecolor='black', linewidth=2, label='Best in candidate group'),
                          Line2D([0], [0], marker='|', color='.35', label=interval_label)],
                 loc='outside upper center', fontsize=9, ncols=2)
    if len(tabs) > 1:
        buttons = tab_strip(chart, layout[0, :], [title for title, _ in conditions], match_axes)

        def select_tab(index, draw=True):
            for i, tab in enumerate(tabs):
                for ax in tab:
                    ax.set_visible(i == index)
                    ax.set_in_layout(i == index)
                buttons[i].color = '.78' if i == index else '.94'
                buttons[i].ax.set_facecolor(buttons[i].color)
            if draw:
                chart.canvas.draw_idle()

        for i, button in enumerate(buttons):
            button.on_clicked(lambda _, index=i: select_tab(index))
        chart.survey_tabs = buttons
        chart.select_survey_tab = select_tab
        select_tab(0, draw=False)
    return chart


def forecast_comparison(conditions, show_plume=False):
    """Forecast vs realized gains per condition, with optional plume-region crosses."""
    regions = (('', 'o', 'Whole target grid'), ('plume_', 'x', 'Truth-defined plume region'))[:1 + bool(show_plume)]
    metrics = [panel for panel in FORECAST_PANELS
               if any(all(forecast_value(row, key) is not None for key in panel[:2])
                      for _, rows in conditions for row in rows)]
    chart, axes = plt.subplots(len(conditions), len(metrics), squeeze=False, num='Forecast and realized improvement', clear=True,
                               figsize=(4.7 * len(metrics), 4.4 * len(conditions) + .7), layout='constrained')
    colors = {'Surface': '#4587b8', 'Winch': '#dd8b42', 'Camera': '#399476'}
    labels = {}
    for panel_axes, (heading, rows) in zip(axes, conditions):
        actions = [r for r in rows if r['panel'].startswith('After ') or
                   (r['panel'] == 'Whole surveys from the prior' and r['label'] in colors)]
        panel_axes[0].set_title(wrap_label(heading, 70), loc='left', fontweight='bold')
        for ax, (predicted, actual, xlabel, ylabel, identity) in zip(panel_axes, metrics):
            for index, row in enumerate(actions, 1):
                sensor = row['label'].removeprefix('Add ')
                color = colors.get(sensor, 'gray')
                for prefix, marker, _ in regions:
                    xkey, ykey = prefix + predicted, prefix + actual
                    x, y = forecast_value(row, xkey), forecast_value(row, ykey)
                    if x is None or y is None:
                        continue
                    ax.errorbar(x, y, xerr=np.array(score_interval(row, xkey))[:, None],
                                yerr=np.array(score_interval(row, ykey))[:, None],
                                marker=marker, color=color, linestyle='none', capsize=2, alpha=.8)
                    ax.annotate(str(index), (x, y), xytext=(4, 3), textcoords='offset points', fontsize=7)
                panel = 'Measurement surveys' if row['panel'] == WHOLE_SURVEYS else row['panel']
                labels[index] = (f"{index}. {panel} / {row['label']}", color)
            ax.set(xlabel=xlabel, ylabel=ylabel)
    # Each panel gets its own square limits: the d0 row works at a much smaller error scale.
    for column, (_, _, _, _, identity) in zip(axes.T, metrics):
        if identity:
            for ax in column:
                limits = [min(0, *ax.get_xlim(), *ax.get_ylim()), max(*ax.get_xlim(), *ax.get_ylim())]
                ax.plot(limits, limits, ':', color='gray')
                ax.set(xlim=limits, ylim=limits, aspect='equal')
                ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.yaxis.set_major_locator(MaxNLocator(4))
    chart.legend(handles=[Line2D([], [], marker=marker, color='.25', linestyle='none', label=label)
                          for _, marker, label in regions], loc='outside upper center', ncols=2)
    max_reps = max(row.get('replicates', 1) for _, rows in conditions for row in rows)
    interval_label = next((row['ci_scope'] for _, rows in conditions for row in rows if 'ci_scope' in row), None)
    if interval_label is None and max_reps > 1:
        interval_label = f'95% CIs from repeats on one fixed truth per row (up to {max_reps}).'
    chart.legend(handles=[Line2D([], [], marker='o', color=color, linestyle='none', label=label)
                          for label, color in labels.values()],
                 title=interval_label or None, loc='outside lower center', ncols=3, fontsize=7)
    return chart
