"""Evaluate survey designs and posterior diagnostics with paired sensor noise."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from info_theory.analysis.decisions import decisions
from info_theory.evaluation.scores import Scorer
from info_theory.fields.truth import initial_field, interpolate, targets
from info_theory.inference.gp import Belief, fit, held_out_probe_log_density
from info_theory.inference.priors import fit_configured_to_d0, kernel, make_prior
from info_theory.observations.simulate import observe, render_image, render_observed_outline
from info_theory.observations.surveys import Survey, boats, camera, guided, pilot_sites, reference
from info_theory.settings import Settings


@dataclass
class CaseResult:
    arrays: dict
    scores: list
    decisions: dict
    settings: Settings


def arm_settings(settings, arm):
    """Settings for one comparison tab: its prior, with d0 drawn only when that prior is fitted to d0."""
    return replace(settings, gp_prior=arm, initial_point_count=settings.initial_point_count if arm == 'd0_fit' else 0)


def evaluate_case(settings, shape, replicate, layout, image=False, camera_kind='outline', target_only=False,
         field=None):
    axes, truth = initial_field(settings, shape) if field is None else field
    prior = Belief(make_prior(settings, axes)[0])
    target_xyz = targets(settings)
    target_truth = interpolate(axes, truth, target_xyz)
    plume = (target_truth >= settings.plume_region_threshold_fraction * target_truth.max()) & (target_truth > 0)
    rng = np.random.default_rng(np.random.SeedSequence([settings.random_seed, replicate, 80]))
    offset = rng.uniform(-.5, .5) if layout == 'shifted' else 0
    designs = dict(zip('SW', boats(settings, offset)))
    designs['C'] = camera(settings, camera_kind)
    designs['G'] = reference(axes, np.sqrt(settings.measurement_noise_variance_grid))
    readings = {}

    def reveal(key):
        if key not in readings:
            stream = np.random.default_rng([settings.random_seed, replicate, ord(key)])
            readings[key] = observe(axes, truth, designs[key], settings, stream)
        return readings[key]

    rows = []
    data = dict(zip('xyz', axes), truth=truth, size=settings.domain_width_m, depth=settings.domain_depth_m,
                camera_kind=camera_kind)
    if image:
        data['camera_image'] = render_image(axes, truth, settings)
        if camera_kind == 'outline' and settings.camera_boundary_noise_sd > 0:
            data['camera_observed_image'] = render_observed_outline(
                data['camera_image'], designs['C'], settings, [settings.random_seed, replicate, ord('C')])
    disabled = set(settings.disabled_comparisons)
    if settings.gp_prior == 'd0_fit':
        # d0 from this field fits the SE hyperparameters only; it is never conditioned on.
        initial_rng = np.random.default_rng([settings.random_seed, replicate, 110])
        points = pilot_sites(settings, settings.initial_point_layout, settings.initial_point_count,
                             settings.initial_point_layout_seed)
        initial = observe(axes, truth, Survey('Initial points', points, settings.d0_noise_sd), settings, initial_rng)
        fitted = fit_configured_to_d0(settings, points, initial.values, settings.measurement_noise_variance_d0)
        prior = Belief(make_prior(fitted, axes)[0])
        data['D0_points_xyz'], data['D0_points_values'] = points, initial.values
    gp = prior.prior.settings
    scorer = Scorer(target_xyz, gp, plume)
    data['gp_hyperparameters'] = np.array(kernel(gp))
    data['gp_configured_mean'] = np.array(gp.prior_configured_mean)
    data['target_xyz'], data['target_truth'], data['plume_target_mask'] = target_xyz, target_truth, plume
    diagnostics = {'': scorer.diagnostics(prior, target_truth)}
    if not target_only:
        data['Initial baseline'] = prior.grid_mean(axes, settings.prediction_chunk_size)
    states = {'': prior}
    baseline_scores = {}

    def held_out_probe_score(baseline_key):
        if baseline_key in baseline_scores:
            return baseline_scores[baseline_key]
        probes = [readings[k] for k in baseline_key if k in 'SWG']
        if not probes:
            return None
        average = held_out_probe_log_density(prior, probes, [settings.random_seed, replicate, 125])
        baseline_scores[baseline_key] = average
        return average
    conditional = {}

    def append(panel, label, score, baseline_key, key, rankable=True):
        if label in disabled or f'{panel}/{label}' in disabled:
            return
        baseline, actual = diagnostics[baseline_key], diagnostics[key]
        target_before, target_after = baseline['target_mse'], actual['target_mse']
        region = {}
        if score.plume_mse is not None:
            region = dict(plume_target_mse=actual['plume_target_mse'],
                          plume_predicted_posterior_variance=baseline['plume_variance'] - score.plume_mse,
                          plume_observed_mse_gain=baseline['plume_target_mse'] - actual['plume_target_mse'],
                          plume_joint_log_density_gain=actual['plume_density'] - baseline['plume_density'], plume_joint_log_density=actual['plume_density'])
        rows.append(dict(panel=panel, label=label, **asdict(score),
                         target_rmse=np.sqrt(target_after),
                         target_mse=target_after,
                         sqrt_mean_posterior_variance=np.sqrt(actual['mean_posterior_variance']),
                         mse_calibration_ratio=actual['mse_calibration_ratio'],
                         model_mse_sd=actual['model_mse_sd'],
                         target_interval_coverage=actual['target_interval_coverage'],
                         log_density_gain_forecast_error=actual['joint_log_density'] - baseline['joint_log_density'] - score.eig,
                         rmse_gain=np.sqrt(target_before) - np.sqrt(target_after),
                         observed_mse_gain=target_before - target_after,
                         mean_posterior_variance=actual['mean_posterior_variance'],
                         joint_log_density=actual['joint_log_density'],
                         joint_log_density_gain=actual['joint_log_density'] - baseline['joint_log_density'],
                         expected_joint_log_density=score.eig - baseline['entropy'],
                         baseline_probe_log_density=held_out_probe_score(baseline_key)
                         if baseline_key in ('S', 'W', 'SW', 'CS', 'CW') else None,
                         predicted_posterior_variance=baseline['mean_posterior_variance'] - score.mse,
                         rankable=rankable, **region))

    names = dict(zip(('G', 'S', 'W', 'C', 'SW', 'CS', 'CW', 'CSW'),
                     ('Grid', 'Surface', 'Winch', 'Camera', 'Surface + Winch',
                      'Camera + Surface', 'Camera + Winch', 'All three')))
    stages = [(baseline, addition, ''.join(k for k in 'CSW' if k in baseline + addition))
              for baseline, additions in {'S': ('W', 'C'), 'W': ('S', 'C'), 'C': ('S', 'W'),
                                          'CS': ('W',), 'CW': ('S',), 'SW': ('C',)}.items()
              for addition in additions
              if f'After {names[baseline]}/Add {names[addition]}' not in disabled
              and f'Add {names[addition]}' not in disabled]
    requested = {key for key, name in names.items() if name not in disabled}
    required = requested | {key for baseline, _, key in stages} | {base for base, _, _ in stages}
    if settings.enable_informed_placement:
        required.update(('C', 'SW', 'CSW'))
    if not target_only:
        required.add('G')
    required.update(key[1:] for key in tuple(required) if key.startswith('C') and len(key) > 1)
    keys = [key for key in names if key in required]
    for key in keys:
        if key == 'G' and key not in requested:
            total = None
        elif key.startswith('C') and len(key) > 1 and camera_kind == 'outline':
            linear = states[key[1:]]
            linear_score = conditional[key[1:]]
            mask_score = scorer.score(linear, (designs['C'],), rng, prior=prior,
                                      linear_designs=tuple(designs[k] for k in key[1:]))
            total = replace(mask_score, eig=linear_score.eig + mask_score.eig,
                            mse=linear_score.mse + mask_score.mse,
                            plume_eig=linear_score.plume_eig + mask_score.plume_eig if plume.any() else None,
                            plume_mse=linear_score.plume_mse + mask_score.plume_mse if plume.any() else None)
        else:
            total = scorer.score(prior, tuple(designs[k] for k in key), rng)
        conditional[key] = total
        belief = fit(prior, [reveal(k) for k in key])
        states[key] = belief
        diagnostics[key] = scorer.diagnostics(belief, target_truth)
        if not target_only and (key in requested or key == 'G'):
            data[names[key]] = belief.grid_mean(axes, settings.prediction_chunk_size)
        if key in requested:
            append('Whole surveys from the prior', names[key], total, '', key)
    data['available_fits'] = np.array([names[k] for k in keys if k in requested])
    for baseline, addition, key in stages:
        stage_rng = np.random.default_rng([settings.random_seed, replicate, ord(addition), *map(ord, baseline)])
        total = scorer.score(states[baseline], (designs[addition],), stage_rng)
        append(f'After {names[baseline]}', f'Add {names[addition]}', total, baseline, key)

    ordinary = (designs['S'], designs['W'])
    guided_designs = guided(ordinary, reveal('C'), settings, rng) if settings.enable_informed_placement and camera_kind == 'outline' else None
    data['guided_feasible'] = guided_designs is not None
    if guided_designs is not None:
        camera_belief = states['C']
        guided_score = scorer.score(camera_belief, guided_designs, rng)
        ordinary_score = scorer.score(camera_belief, ordinary, rng)
        guided_only_score = scorer.score(prior, guided_designs, rng)
        measurements = []
        for key, design in zip('SW', guided_designs):
            reading = observe(axes, truth, design, settings,
                              np.random.default_rng([settings.random_seed, replicate, ord(key)]))
            measurements.append(reading)
            data[f'Guided_{key}_xyz'], data[f'Guided_{key}_values'] = design.xyz, reading.values
        panel = 'Boat actions after observing the mask'
        append(panel, 'Ordinary boats + mask', ordinary_score, 'C', 'CSW')
        for label, selected, score, before, category in (
            ('Guided boats + mask', [*measurements, readings['C']], guided_score, 'C', panel),
            ('Guided boats only', measurements, guided_only_score, '', 'Boat-only fits given layout'),
        ):
            belief = fit(prior, selected)
            if not target_only:
                data[label] = belief.grid_mean(axes, settings.prediction_chunk_size)
            states[label] = belief
            diagnostics[label] = scorer.diagnostics(belief, target_truth)
            append(category, label, score, before, label)
        append('Boat-only fits given layout', 'Ordinary boats only', conditional['SW'],
               '', 'SW')
    fit_keys = list(diagnostics)
    data['target_posterior_fit_names'] = np.array(['Initial baseline',
                                                    *(names.get(k, k) for k in fit_keys[1:])])
    data['target_posterior_mean'] = np.stack([diagnostics[k]['mean'] for k in fit_keys])
    data['target_posterior_sd'] = np.stack([diagnostics[k]['sd'] for k in fit_keys])
    for key in 'SWCG':
        reading = reveal(key)
        data[f'{reading.survey.name}_xyz'] = reading.survey.xyz
        data[f'{reading.survey.name}_values'] = reading.values
    return CaseResult(data, rows, decisions(rows), settings)


def evaluate_comparison(settings, shape, replicate, layout, image, camera_kind, field=None):
    """Evaluate each prior using the same field, sensor layouts, and measurement streams."""
    field = initial_field(settings, shape) if field is None else field
    return [
        evaluate_case(arm_settings(settings, arm), shape, replicate, layout,
                      image=image and index == 0, camera_kind=camera_kind,
                      target_only=index > 0 and not image, field=field)
        for index, arm in enumerate(settings.comparison_priors)
    ]
