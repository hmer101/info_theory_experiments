# Report figures for root.tex

Generated 2026-12-07 from a fresh `run.py` cohort run (current Settings: `multi_peak` family,
48 fields x 3 noise repeats, brightness camera, priors `ensemble_hyperparameters`, `d0_fit`).
The figures used by the report are included in this directory.
Bar/scatter charts come as both `.pdf` (vector, preferred) and `.png`; 3-D scatter plots are `.png` only.
Every figure is drawn at its printed size (6.3 in = `\linewidth` of root.tex), so include them with
`width=\linewidth` and the fonts come out at 7-9 pt.

Survey comparison figures: combined surveys are removed. The Measurement surveys row shows Grid,
Surface, Winch and Camera only, and the rows after a two-sensor baseline (After Camera + Surface etc.)
are dropped, leaving After Surface / After Winch / After Camera. Columns are MPV = predicted mean posterior variance (concentration²),
MSE = realized target-grid MSE (concentration²), EIG = expected information gain (nats),
LPD = realized joint log predictive density (nats); state these in the caption.

| File | root.tex placeholder |
|---|---|
| `ground_truth_fields_2x2.png` | Ground truth data: 2x2 of four cohort truth fields (Field 1 is the example field used below) |
| `sensor_readings.png` | Take measurements, Fig 1: surface + winch readings (3-D) and camera brightness image |
| `sensor_fits_ensemble_hyperparameters_1x3.png` | Take measurements: GP fits from Surface only / Winch only / Camera only, ensemble hyperparameters |
| `truth_vs_gp_all_sensors.png` | Fit GP model: ground truth next to GP fit using all three sensors (ensemble hyperparameters) |
| `forecast_vs_realized_whole_grid.{pdf,png}` | Results 1: forecast vs realized improvement, cohort, whole target grid only (rows = ensemble hyperparameters, fit on d0) |
| `survey_regret_ensemble_hyperparameters.{pdf,png}` | Results 2: survey selection regret, ensemble hyperparameters |
| `survey_regret_d0_fit.{pdf,png}` | Results 2: survey selection regret, hyperparameters fit on d0 |
| `survey_comparison_ensemble_hyperparameters.{pdf,png}` | Results 3: cohort survey comparison, ensemble hyperparameters |
| `survey_comparison_d0_fit.{pdf,png}` | Results 3: cohort survey comparison, hyperparameters fit on d0 |
| `charles_experiment.png` | Problem section (supplied by the author) |
| `sample.pdf` | Original LaTeX test image; unused, can be deleted |
