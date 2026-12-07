"""Interactive 3D plume and reconstruction viewer."""

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np

def format_title(title, time_seconds, use_minutes):
    time = f'{time_seconds / 60:.1f} min' if use_minutes else f'{time_seconds:.0f} s'
    return f'{title} | t = {time}'


def interactive_volume_comparison_3d(x, y, z, truth_frames, times, clim, fit_estimate, *,
                                     min_concentration=0.0, name='3D ground truth vs estimate',
                                     vertical_exaggeration=4, marker_alpha_floor=0, estimate_tabs=None,
                                     max_points=None, marker_alpha=None, marker_size=8):
    """Open the two-panel 3-D viewer.

    Args:
        x, y, z: cell-centre coordinates (m); z is elevation (surface at 0).
        truth_frames: (ny, nx, nz, nt) ground truth, the 2-D field layout plus depth.
        times: (nt,) frame times (s).
        clim: [lo, hi] colour and opacity scale.
        fit_estimate: function(frame_index) -> (field, samples, title). field is
            (ny, nx, nz); samples is an (n, 3) [x, y, z] array or None, drawn as
            red circles on the ground-truth panel (where the truth was read).
            Called once for the first frame, then on every "Refit" press.
        min_concentration: cells below this value are not drawn (concentration units).
        name: figure window name and super-title.
        vertical_exaggeration: box-aspect stretch of z so a thin layer stays visible.
        estimate_tabs: optional mapping from tab labels to fit_estimate-style callbacks.
        max_points: if set, draw at most this many visible cells, evenly thinned from
            the visible ones (the peak cell is always kept); None draws them all.
        marker_alpha: fixed marker opacity; None makes opacity rise with concentration.
        marker_size: scatter marker size (points^2).

    Returns:
        The figure (widgets are kept on it, so callbacks stay alive).
    """
    truth_frames = np.asarray(truth_frames, dtype=float)
    times = np.asarray(times, dtype=float).ravel()
    nframes = truth_frames.shape[3]
    if truth_frames.shape[:3] != (len(y), len(x), len(z)) or times.size != nframes:
        raise ValueError('truth_frames must be (ny, nx, nz, nt) matching x, y, z and times')
    dt_frame = times[1] - times[0] if nframes > 1 else 0
    use_minutes = dt_frame > 10

    figure = plt.figure(figsize=(1400 / 96, 760 / 96), dpi=96)
    figure.canvas.manager.set_window_title(name)
    figure.suptitle(name)
    figure.text(0.5, 0.115, f'Drag a panel to rotate. Vertical scale exaggerated {vertical_exaggeration:g}x. '
                f'Cells below {min_concentration:g} hidden.', ha='center', color='0.35')
    axes = figure.subplots(1, 2, subplot_kw={'projection': '3d', 'computed_zorder': False})
    figure.subplots_adjust(left=0.02, right=0.88, bottom=0.14, top=0.9, wspace=0.05)
    # Grids in (x, y, z) order; fields are swapped to match when drawn.
    coordinates = np.meshgrid(x, y, z, indexing='ij')
    scale = Normalize(*clim, clip=True)
    colormap = plt.get_cmap('viridis')
    bounds = []
    for centres in (x, y, z):
        half_width = (centres[1] - centres[0]) / 2 if len(centres) > 1 else 0.5
        bounds.append((centres[0] - half_width, centres[-1] + half_width))
    for axis in axes:
        axis.set(xlabel='x (m)', ylabel='y (m)', zlabel='z (m)')
        axis.set_box_aspect([np.ptp(b) for b in bounds[:2]] + [vertical_exaggeration * np.ptp(bounds[2])])
        axis.view_init(elev=28, azim=-60)
    colorbar_axes = figure.add_axes([0.91, 0.3, 0.015, 0.5])
    figure.colorbar(ScalarMappable(norm=scale, cmap=colormap), cax=colorbar_axes, label='Concentration')

    def draw_volume(axis, field):
        # One scatter of the visible cells; opacity rises with concentration.
        values = np.asarray(field, dtype=float).swapaxes(0, 1)
        visible = np.flatnonzero(np.isfinite(values) & (values >= min_concentration) & (values > 0))
        if max_points is not None and len(visible) > max_points:
            peak = np.nanargmax(np.where(np.isfinite(values), values, -np.inf))
            visible = np.unique(np.r_[visible[np.linspace(0, len(visible) - 1, max_points - 1, dtype=int)], peak])
        shown = values.ravel()[visible]
        colours = colormap(scale(shown))
        colours[:, 3] = marker_alpha if marker_alpha is not None else np.maximum(marker_alpha_floor,
                                                                                 np.sqrt(scale(shown)))
        return axis.scatter(*(c.ravel()[visible] for c in coordinates), c=colours, s=marker_size, linewidths=0,
                            depthshade=False)

    def fix_limits(axis):
        # Adding scatters can autoscale 3-D axes; keep the domain box fixed.
        axis.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2])

    callbacks = list(estimate_tabs.values()) if estimate_tabs else [fit_estimate]
    state = {'frame': 0, 'truth': None, 'estimate': None, 'samples': None, 'active_tab': 0}

    def show_truth(frame):
        if state['truth'] is not None:
            state['truth'].remove()
        state['truth'] = draw_volume(axes[0], truth_frames[..., frame])
        axes[0].set_title(format_title('Ground truth', times[frame], use_minutes))
        fix_limits(axes[0])

    def show_estimate(frame):
        field, samples, title = callbacks[state['active_tab']](frame)
        for key in ('estimate', 'samples'):
            if state[key] is not None:
                state[key].remove()
                state[key] = None
        state['estimate'] = draw_volume(axes[1], field)
        if samples is not None:
            state['samples'] = axes[0].scatter(*np.asarray(samples).T, s=12, facecolors='none',
                                               edgecolors='#da452a', linewidths=0.7, depthshade=False)
        axes[1].set_title(title)
        fix_limits(axes[0])
        fix_limits(axes[1])

    show_truth(0)
    show_estimate(0)

    def on_slider(value):
        frame = int(value)
        if frame != state['frame']:
            state['frame'] = frame
            show_truth(frame)
            figure.canvas.draw_idle()

    if nframes > 1:
        figure.text(0.02, 0.055, 'Time', va='center')
        slider_axes = figure.add_axes([80 / 1400, 30 / 760, 1050 / 1400, 25 / 760])
        slider = Slider(slider_axes, '', 0, nframes - 1, valinit=0, valstep=1)
        slider.valtext.set_visible(False)
        slider.on_changed(on_slider)

        def on_key(event):
            moves = {'right': 1, 'up': 1, 'left': -1, 'down': -1, 'pageup': 10, 'pagedown': -10}
            if event.key in moves:
                slider.set_val(np.clip(slider.val + moves[event.key], 0, nframes - 1))

        figure.canvas.mpl_connect('key_press_event', on_key)
        figure.time_slider = slider

    if estimate_tabs:
        tab_buttons = []
        for index, label in enumerate(estimate_tabs):
            button_ax = figure.add_axes([.37 + .17 * index, .026, .16, .054])
            tab_buttons.append(Button(button_ax, label, color='.78' if index == 0 else '.94', hovercolor='.85'))

        def select_estimate_tab(index, draw=True):
            state['active_tab'] = index
            show_estimate(state['frame'])
            for i, tab in enumerate(tab_buttons):
                tab.color = '.78' if i == index else '.94'
                tab.ax.set_facecolor(tab.color)
            if draw:
                figure.canvas.draw_idle()

        for i, tab in enumerate(tab_buttons):
            tab.on_clicked(lambda _, index=i: select_estimate_tab(index))
        figure.estimate_tabs = tab_buttons
        figure.select_estimate_tab = select_estimate_tab
    else:
        button = Button(figure.add_axes([0.85, 0.025, 0.13, 0.055]), 'Refit GP at slider time')

        def on_refit(_event):
            button.label.set_text('Fitting...')
            figure.canvas.draw()
            figure.canvas.flush_events()
            show_estimate(state['frame'])
            button.label.set_text('Refit GP at slider time')
            figure.canvas.draw_idle()

        button.on_clicked(on_refit)
        figure.refit_button = button
    return figure
