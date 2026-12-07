# Information-theoretic plume surveys

Compare a surface probe, a winched probe, and an aerial camera for mapping synthetic 3D dye plumes. The [report source](docs/write_up/root.tex) and [figures](docs/write_up/figures/) describe the model and results.

## Run from a checkout

Copy this directory on its own and use Python 3.11 or later. From the directory:

```sh
python -m pip install .
python run.py pilot --no-show
python run.py cohort --no-show
```

For direct use with `python run.py`, you can also install the dependencies with `python -m pip install -r requirements.txt`. That file includes Numba for the time-dependent example.

The installed `info-theory` command and `python -m info_theory` take the same arguments. Run with `--help` for all modes. The default mode is `cohort`. Omit `--no-show` to display plots. The run writes to a dated subdirectory of the nearest workspace’s `2_test_results`, with an optional `--output PATH` override. Installed runs use the working directory to find that workspace. With a source checkout outside a workspace, runs create a local `2_test_results` directory.

Use `reopen` to regenerate figures from a saved case or truth gallery.

```sh
python run.py reopen --case PATH/reference.npz --output PATH/figures --no-show
```

The time-dependent example uses Numba for the advection–diffusion step.

```sh
python -m pip install '.[dynamics]'
python -m info_theory.studies.dynamics --output-directory PATH --no-show
```

## Settings and code

| Location | Responsibility |
| --- | --- |
| [fields](src/info_theory/fields/) | Domain size, simulator defaults, initial fields, and plume libraries |
| [observations](src/info_theory/observations/) | Survey layouts, sensor noise, and camera models |
| [inference](src/info_theory/inference/) | GP priors and posterior updates |
| [evaluation](src/info_theory/evaluation/) | Per-case scores and matched controls |
| [studies](src/info_theory/studies/) | Run settings, cohort and sensitivity runs, calibration, and forecast studies |
| [analysis](src/info_theory/analysis/) | Saved-run summaries and forecast models |
| [plotting](src/info_theory/plotting/) | Interactive viewers and report figures |

The experiment combines the domain, observation, inference, and evaluation settings into a flat `Settings` record. Existing NPZ files and settings snapshots can be read by the new package. Edit `src/info_theory/studies/settings.py` for pilot and sweep defaults and `CohortSettings` in `src/info_theory/studies/paired_cohort.py` for the cohort size, noise repeats, and field selection.

## Study and analysis commands

Each module lists its arguments with `python -m MODULE --help`.

| Module | Purpose |
| --- | --- |
| `info_theory.studies.paired_cohort` | Compare priors on a saved or newly generated field cohort |
| `info_theory.studies.calibration_study` | Compare calibration variants on training and validation field libraries |
| `info_theory.studies.followup` | Run matched linear, camera, and pilot controls or predict from a saved pilot model |
| `info_theory.studies.generalization` | Generate plume libraries and run layout, replication, and sensitivity studies |
| `info_theory.evaluation.validation` | Run stand-alone matched and refit controls |
| `info_theory.analysis.analyze` | Analyze saved per-case predictions and realized gains |
| `info_theory.analysis.reporting` | Summarize saved case archives |
| `info_theory.analysis.generalization_analysis` | Assess forecasts across layout and sensitivity studies |
| `info_theory.analysis.generalization_model` | Export, confirm, or use a saved forecast model |
| `info_theory.analysis.value_conditioned` | Evaluate forecasts conditioned on measurement values |

## Tests and report

Install the project in editable mode and run the tests from this directory.

```sh
python -m pip install -e .
python -m unittest discover -s tests -t .
```

With LaTeX and latexmk installed, run `latexmk -pdf root.tex` from `docs/write_up/`.
