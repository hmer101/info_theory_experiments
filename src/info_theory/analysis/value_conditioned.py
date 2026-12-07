"""Check value-conditioned Gaussian approximations for planning an outline survey."""

import argparse
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import log_ndtr

from info_theory.analysis.generalization_analysis import extract, score_predictions
from info_theory.evaluation.scores import factor_logdet, target_factor
from info_theory.inference.gp import Belief, OutlineUpdate, Prior, fit
from info_theory.observations.surveys import Readings, Survey, camera
from info_theory.result_io import load_npz, read_json_field, save_json, save_npz
from info_theory.settings import Settings


def camera_scores(cfg, record, z):
    pilot = Survey('Pilot', record['pilot_xyz'], cfg.d0_noise_sd)
    target = Survey('Target', record['target_xyz'], 0.)
    design = camera(cfg)
    prior = Prior(cfg, z)
    belief = fit(Belief(prior), [Readings(pilot, np.zeros(len(pilot.xyz)))])
    outline = OutlineUpdate(belief, design)
    covariance = outline.cov
    cross = belief.cov((design,), (target,))
    target_cov = belief.cov((target,), (target,))
    whitened = solve_triangular(target_factor(target_cov, 1e-9), cross.T, lower=True)
    conditioned = covariance - whitened.T @ whitened
    gram = cross @ cross.T
    predictor = cho_solve(belief.factor, prior.cross((pilot,), (design,)))
    location = outline.mean + record['pilot_readings'] @ predictor
    nodes, weights = hermgauss(32)
    standardized = (location[:, :, None] + np.sqrt(2 * np.diag(covariance))[None, :, None] * nodes) / design.sd
    log_fisher = -standardized**2 - np.log(2 * np.pi * design.sd**2)
    log_fisher -= log_ndtr(standardized) + log_ndtr(-standardized)
    precision = np.exp(log_fisher) @ weights / np.sqrt(np.pi)
    approximate_noise = 1 / np.maximum(precision, 1e-12)
    camera_mpv, camera_eig = [], []
    for variance in approximate_noise:
        post = covariance.copy()
        post_cond = conditioned.copy()
        post.flat[::len(post)+1] += variance
        post_cond.flat[::len(post)+1] += variance
        first = target_factor(post, 0)
        second = target_factor(post_cond, 0)
        camera_mpv.append(np.trace(cho_solve((first, True), gram)) / len(target.xyz))
        camera_eig.append(.5 * (factor_logdet(first) - factor_logdet(second)))
    return dict(mpv_gain=np.array(camera_mpv), eig=np.array(camera_eig))


def evaluate(output, record_path, fields_path):
    record = extract(record_path)
    cfg = Settings.from_snapshot(read_json_field(record, 'settings')) if 'settings' in record else Settings()
    with load_npz(fields_path) as truth:
        z = truth['z']
    approximations = camera_scores(cfg, record, z)
    families, index = record['family'], record['index']
    selected = index >= (index.max() + 1) * 2 // 3 if 'confirmation' not in record_path.parts else np.ones(len(index), bool)
    results = {}
    raw = dict(family=families, index=index, selected=selected)
    for key, value in approximations.items():
        static = np.broadcast_to(record[key], record['sensor_gains'].shape)
        dynamic = static.copy()
        dynamic[:, -1] = value
        raw[f'{key}_static'] = static
        raw[f'{key}_conditioned'] = dynamic
        results[key] = {}
        for family in np.unique(families):
            subset = selected & (families == family)
            results[key][family] = {}
            for label, scores in (('static', static), ('conditioned', dynamic)):
                summary = score_predictions(scores[subset], None, record['sensor_gains'][subset],
                                            record['baseline_rmse'][subset], record['prior_rmse'][subset],
                                            int(record['repetitions']))
                summary['mae'] = summary['gap_bias'] = None
                results[key][family][label] = summary
    save_json(output, results)
    save_npz(output.with_suffix('.npz'), **raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--field-library', type=Path, required=True)
    parser.add_argument('--measurements', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.output, args.measurements, args.field_library)


if __name__ == '__main__':
    main()
