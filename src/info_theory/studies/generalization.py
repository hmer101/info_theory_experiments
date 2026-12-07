"""Compare sensor-gain forecasts on independent simulator plume families."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve

from info_theory.analysis.pilot_forecast import pilot_features
from info_theory.evaluation.scores import Scorer, linear_models, target_factor
from info_theory.fields.plume_fields import generate
from info_theory.fields.settings import PLUME_FAMILIES
from info_theory.fields.truth import targets
from info_theory.inference.gp import Belief, OutlineUpdate, Prior, fit
from info_theory.observations.settings import DenseSurveySettings, PILOT_LAYOUTS
from info_theory.observations.simulate import truth_values
from info_theory.observations.surveys import Readings, Survey, boats, camera, pilot_sites
from info_theory.result_io import load_npz, read_json, read_json_field, save_json, save_npz
from info_theory.settings import Settings


@dataclass(frozen=True)
class GeneralizationSettings:
    """Define independent plume families and the pilot layouts used to test forecast transfer."""

    # Layouts to sweep. Choose any subset of surface, casts, uniform, halton, and hybrid (defined above).
    pilot_layouts: tuple[str, ...] = PILOT_LAYOUTS
    # Initial reading counts evaluated for each selected layout.
    pilot_reading_counts: tuple[int, ...] = (16, 64, 160)
    # Seed for the main comparison layouts.
    pilot_layout_seed: int = 602
    # Number of independent simulator fields generated for each selected family.
    fields_per_family: int = 72
    # Independent sensor-noise draws per simulator field.
    repetitions: int = 4
    # Seed for independent simulator field parameters.
    truth_seed: int = 15027
    # Options: 'shallow' near surface, 'deep' near bottom, 'compact' narrow, 'broad' wide.
    # 'multiple' uses several peaks, 'ridge' a winding band, 'stratified' a layer, 'combined' peaks and a ridge.

    # 'surface_ridge' confines the ridge near the surface. 'bottom_cluster' puts several peaks near the bottom.

    # 'smooth_high_contrast' uses broad, smoothly varying features above a low background.
    # 'multi_peak' overlaps 2-4 similar-sized peaks, giving irregular outlines.
    families: tuple[str, ...] = PLUME_FAMILIES
    # Pilot layouts to repeat. Uses the same options as pilot_layouts.
    replication_layouts: tuple[str, ...] = ('surface', 'casts', 'halton', 'hybrid')
    # Additional layout seeds for the replication experiment.
    replication_seeds: tuple[int, ...] = (901, 1420)
    # Pilot layouts to stress-test. Uses the same options as pilot_layouts.
    sensitivity_layouts: tuple[str, ...] = ('casts', 'halton', 'hybrid')
    # Fixed number of initial readings for replication and sensitivity cases.
    comparison_pilot_readings: int = 64
    # Each tuple is (stress, survey density, GP prior). Stress: 'nominal' uses default noise/threshold,
    # 'probe_noise' doubles true probe noise, 'camera_drift' shifts the true camera threshold.

    # Density: 'full' uses DenseSurveySettings, 'similar_count' makes candidate counts comparable.
    # GP prior: 'planning' uses the default vertical scale, 'short' uses 0.4 m, 'long' uses 1.6 m.
    sensitivity_conditions: tuple[tuple[str, str, str], ...] = (
        ('probe_noise', 'full', 'planning'),
        ('camera_drift', 'full', 'planning'),
        ('nominal', 'similar_count', 'planning'),
        ('nominal', 'full', 'short'),
        ('nominal', 'full', 'long'),
    )


@dataclass(frozen=True)
class Condition:
    layout: str
    count: int
    seed: int = 602
    stress: str = 'nominal'
    survey_density: str = 'full'
    prior: str = 'planning'

    @property
    def key(self):
        return f'{self.layout}_{self.count}_{self.seed}_{self.stress}_{self.survey_density}_{self.prior}'


def conditions(stage, suite):
    if stage == 'layouts':
        return [Condition(layout, count, suite.pilot_layout_seed) for count in suite.pilot_reading_counts
                for layout in suite.pilot_layouts]
    if stage == 'replication':
        return [Condition(layout, suite.comparison_pilot_readings, seed) for seed in suite.replication_seeds
                for layout in suite.replication_layouts]
    return [Condition(layout, suite.comparison_pilot_readings, suite.pilot_layout_seed,
                      stress, density, prior)
            for layout in suite.sensitivity_layouts
            for stress, density, prior in suite.sensitivity_conditions]


def designs_for(cfg, density):
    if density == 'similar_count':
        cfg = replace(cfg, surface_sample_spacing_m=5, winch_depth_interval_m=.45)
    return (*boats(cfg), camera(cfg))


def noiseless_values(axes, fields, surveys, cfg):
    return [np.stack(values, axis=1)
            for values in zip(*(truth_values(axes, field, surveys, cfg) for field in fields))]


def evaluate(cfg, condition, axes, clean, pilot, target, surveys, repetitions, noise_offset):
    if condition.prior != 'planning':
        scale = .4 if condition.prior == 'short' else 1.6
        cfg = replace(cfg, prior_configured_vertical_length_scale_m=scale)
    prior = Prior(cfg, axes[2])
    _, operators = linear_models(prior, (pilot, *surveys), target, [(0,), (0, 1), (0, 2)], 1e-9)
    (baseline_gain, _, _, _), *probe_models = operators
    from_pilot = fit(Belief(prior), [Readings(pilot, np.zeros(condition.count))])
    outline = OutlineUpdate(from_pilot, surveys[2])
    cross = from_pilot.cov((target,), (surveys[2],))
    camera_zero = outline.mean.copy()
    pilot_to_camera = cho_solve(from_pilot.factor, prior.cross((pilot,), (surveys[2],))).T
    truth, pilot_clean, *sensor_clean = (np.repeat(x, repetitions, axis=1) for x in clean)
    noise_scale = 2 if condition.stress == 'probe_noise' else 1
    start = pilot_clean + np.random.default_rng(9013 + noise_offset).normal(0, noise_scale * pilot.sd, pilot_clean.shape)
    observed = [v + np.random.default_rng(697 + i + noise_offset).normal(
        0, survey.sd * (noise_scale if survey.kind == 'point' else 1), v.shape)
        for i, (v, survey) in enumerate(zip(sensor_clean, surveys))]
    threshold = cfg.camera_detection_threshold + (.25 if condition.stress == 'camera_drift' else 0)
    baseline_mean = baseline_gain @ start
    baseline_rmse = np.sqrt(np.mean((truth - baseline_mean)**2, axis=0))
    prior_rmse = np.sqrt(np.mean(truth**2, axis=0))
    after = []
    for values, (gain, *_other) in zip(observed, probe_models):
        error = truth - gain @ np.vstack((start, values))
        after.append(np.sqrt(np.mean(error**2, axis=0)))
    masks = observed[2] >= threshold
    camera_means = camera_zero[:, None] + pilot_to_camera @ start
    camera_after = np.empty(len(baseline_rmse))
    for i, mask in enumerate(masks.T):
        outline.mean = camera_means[:, i]
        pseudo, variance = outline.sites(mask)
        cov = outline.cov.copy()
        cov.flat[::len(cov)+1] += variance
        correction = cross @ cho_solve((target_factor(cov, 0), True), pseudo - outline.mean)
        camera_after[i] = np.sqrt(np.mean((truth[:, i] - baseline_mean[:, i] - correction)**2))
    after = np.column_stack((*after, camera_after))
    scorer = Scorer(target.xyz, replace(cfg, rmse_predictive_draw_count=1024, outline_predictive_draw_count=24))
    score_rng = np.random.default_rng(11503)
    scores = [scorer.score(from_pilot, (survey,), score_rng) for survey in surveys]
    return dict(pilot_readings=start.T, pilot_xyz=pilot.xyz, features=pilot_features(start, pilot, cfg),
                noise_free_pilot=np.repeat(clean[1], repetitions, axis=1).T,
                prior_rmse=prior_rmse, baseline_rmse=baseline_rmse, sensor_rmse=after,
                sensor_gains=baseline_rmse[:, None] - after, target_xyz=target.xyz,
                eig=[s.eig for s in scores], mpv_gain=[s.mse for s in scores],
                gp_gain=[s.predicted_rmse_gain for s in scores],
                survey_counts=[len(s.xyz) for s in surveys])


def run_designs(cfg, dataset, output, selected, repetitions):
    with load_npz(dataset) as data:
        fields = data['fields']
        axes = tuple(data[k] for k in 'xyz')
        family, index = data['family'], data['index']
    target = Survey('Target', targets(cfg), 0.)
    library = read_json(dataset.parent / 'config.json')
    noise_offset = library['truth_seed'] - 15027
    fixed_values = {}
    for entry in selected:
        path = output / f'{entry.key}.npz'
        settings_snapshot = json.loads(json.dumps(asdict(cfg)))
        if path.exists():
            with load_npz(path) as saved:
                if int(saved['repetitions']) != repetitions:
                    raise ValueError(f'{path} was generated with a different repetition count.')
                if 'settings' in saved:
                    saved_settings = Settings.from_snapshot(read_json_field(saved, 'settings'))
                    if json.loads(json.dumps(asdict(saved_settings))) != settings_snapshot:
                        raise ValueError(f'{path} was generated with different settings. Use a new output directory.')
            continue
        layout = pilot_sites(cfg, entry.layout, entry.count, entry.seed)
        pilot = Survey('Pilot', layout, cfg.d0_noise_sd)
        surveys = designs_for(cfg, entry.survey_density)
        if entry.survey_density not in fixed_values:
            fixed_values[entry.survey_density] = noiseless_values(axes, fields, (target, *surveys), cfg)
        truth, *sensor_values = fixed_values[entry.survey_density]
        pilot_values, = noiseless_values(axes, fields, (pilot,), cfg)
        result = evaluate(cfg, entry, axes, (truth, pilot_values, *sensor_values),
                          pilot, target, surveys, repetitions, noise_offset)
        metadata = json.dumps(asdict(entry))
        save_npz(path, **result, condition=metadata, family=np.repeat(family, repetitions),
                            index=np.repeat(index, repetitions), repetitions=repetitions,
                            settings=json.dumps(settings_snapshot))
        print(f'Completed {entry.key}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('generate', 'layouts', 'replication', 'sensitivity'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--condition', type=Path, help='Replay the condition saved in a measurement result.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = replace(Settings(), **asdict(DenseSurveySettings()))
    suite = GeneralizationSettings()
    dataset = args.output / 'simulator_fields.npz'
    if args.stage == 'generate':
        families = suite.families
        generate(cfg, dataset, suite.fields_per_family, suite.truth_seed, families)
        save_json(args.output / 'config.json', dict(settings=asdict(cfg), families=families,
                  fields_per_family=suite.fields_per_family, repetitions=suite.repetitions,
                  truth_seed=suite.truth_seed, pilot_noise_seed=9013 + suite.truth_seed - 15027,
                  survey_noise_seeds=[s + suite.truth_seed - 15027 for s in (697, 698, 699)]))
    else:
        selected = conditions(args.stage, suite)
        if args.condition is not None:
            with load_npz(args.condition) as record:
                selected = [Condition(**read_json_field(record, 'condition'))]
        run_designs(cfg, dataset, args.output, selected, suite.repetitions)


if __name__ == '__main__':
    main()
