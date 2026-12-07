"""Read and write experiment artifacts using the existing NPZ and JSON schemas."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from info_theory.inference.settings import COMPARISON_PRIOR_LABELS


COMBINATION_NAMES = ('Surface', 'Winch', 'Camera', 'Surface + Winch', 'Camera + Surface', 'Camera + Winch')


def load_npz(path):
    return np.load(path, allow_pickle=False)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_json_field(record, name):
    return json.loads(record[name].item())


def save_json(path, data, *, indent=2, allow_nan=True):
    Path(path).write_text(json.dumps(data, indent=indent, allow_nan=allow_nan) + '\n', encoding='utf-8')


def save_npz(path, **arrays):
    """Publish a complete compressed archive by renaming a temporary file in the same directory."""
    path = Path(path)
    if path.suffix != '.npz':
        path = path.with_name(path.name + '.npz')
    with TemporaryDirectory(dir=path.parent, prefix=f'.{path.stem}-') as folder:
        temporary = Path(folder) / path.name
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


def arm_suffix(index, key):
    """Suffix for fit grids from secondary comparison priors."""
    return '' if index == 0 else f' [{key}]'


def save_comparison(path, arms, results, group):
    first, *rest = results
    record = dict(first.arrays, scores=json.dumps(first.scores), decisions=json.dumps(first.decisions),
                  settings=json.dumps(asdict(first.settings)))
    for index, (arm, result) in enumerate(zip(arms[1:], rest, strict=True), 1):
        for key, values in result.arrays.items():
            if key in COMBINATION_NAMES:
                record[key + arm_suffix(index, arm)] = values
            elif key.startswith('D0_points'):
                record[key] = values
    hyperparameters = [[float(result.arrays['gp_configured_mean']), *result.arrays['gp_hyperparameters']]
                       for result in results]
    save_npz(path, **record, arm_keys=np.array(arms), report_group=group,
             arm_scores=json.dumps([result.scores for result in results]),
             arm_decisions=json.dumps([result.decisions for result in results]),
             arm_hyperparameters=np.array(hyperparameters))


def arm_conditions(data):
    """[(tab label, score rows)] for a saved case, including cases saved before comparison_priors existed."""
    if 'arm_scores' in data:
        return [(COMPARISON_PRIOR_LABELS[key][0], rows)
                for key, rows in zip(data['arm_keys'].tolist(), read_json_field(data, 'arm_scores'))]
    conditions = [('Without initial survey ($d_0$)', read_json_field(data, 'scores'))]
    if 'scores_with_d0' in data:
        conditions.append(('With initial survey ($d_0$, conditioned on)', read_json_field(data, 'scores_with_d0')))
    return conditions
