from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationSettings:
    # Seed for scenario and measurement-noise streams in the regular runner.
    random_seed: int = 10

    # Number of target cells in (x, y, z). Every survey metric uses these same target points.
    target_grid_shape: tuple = (12, 12, 8)
    # Diagonal regularization for target-grid joint density, as a fraction of GP signal variance.
    target_jitter_fraction: float = 1e-9
    # Shift target cell centres in each dimension by this fraction of a cell. Use 0 for centred targets.
    target_shift_cells: float = 0
    # Number of possible camera outlines simulated to estimate information gain.
    outline_predictive_draw_count: int = 8

    # Truth-relative cutoff for the retrospective plume-region plot.
    plume_region_threshold_fraction: float = 0.05

    # Use () to include all fits. Accepted whole-survey names: Grid, Surface, Winch, Camera,
    # Surface + Winch, Camera + Surface, Camera + Winch, and All three.

    # Use Add Surface, Add Winch, or Add Camera to suppress that action at all baselines.
    # Use After <baseline>/Add <sensor> to suppress the action at one baseline, e.g. After Surface/Add Winch.

    # Guided labels: Ordinary boats + mask, Guided boats + mask, Ordinary boats only, Guided boats only.
    # A suppressed fit can still be calculated internally as the starting point for a requested comparison.
    disabled_comparisons: tuple[str, ...] = ()
    # Number of simulated outcomes used to estimate the change in target-grid RMSE.
    rmse_predictive_draw_count: int = 64
