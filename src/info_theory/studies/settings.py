from dataclasses import dataclass
import json

from info_theory.fields.settings import REFERENCE_TRUTH_SHAPES


# Measurement survey layouts and noise conditions included in the sensitivity sweep.
SWEEP_CONDITIONS = ('baseline', 'sparse_surface', 'sparse_stations', 'sparse_profiles',
                    'coarse_camera', 'noisy_points', 'uncertain_outline', 'shifted')


@dataclass(frozen=True)
class RunSettings:
    """Choose which experiment run.py launches and how it displays results."""

    # 'pilot': one reference field. 'cohort': independent fields with whole-field confidence intervals.
    # 'sweep': layout and noise sensitivities. 'matched': generate and fit truths under the same GP.
    mode: str = 'cohort'
    # Open the interactive plots and truth gallery. False saves figures without showing them.
    show_plots: bool = True

    # 'outline' uses binary plume classifications. 'brightness' uses noisy depth-weighted brightness
    # with known gain and offset (camera_brightness_*). Default was 'outline' before 2026-12-07.
    camera_kind: str = 'brightness'
    # Independent measurement-noise repeats per fixed field and layout in pilot and sweep modes.
    replicates: int = 3
    # Maximum number of case processes. Use 1 to run sequentially.
    workers: int = 1
    # Sweep options: 'reference' uses the default simulator field, 'shallow' a near-surface plume,
    # 'deep' a submerged plume, and 'narrow' a horizontally compact plume.
    truth_shapes: tuple[str, ...] = REFERENCE_TRUTH_SHAPES
    # True runs only the nominal condition per truth. False uses sweep_conditions below.
    # All conditions share the same d0 sites and keep the target grid fixed.

    # baseline: configured measurement layout and noise. sparse_surface: double the surface stride on x and y.
    # sparse_stations: double the winch station stride on x and y. sparse_profiles: double its depth stride.

    # coarse_camera: double the camera observation spacing. noisy_points: triple the point-probe noise SD.
    # uncertain_outline: double the outline detection noise SD. shifted: offset the two measurement boat lattices.

    # noisy_points also uses the noisier probes for d0. Its d0 locations stay fixed.
    sweep_conditions: tuple[str, ...] = SWEEP_CONDITIONS
    # Override the selected conditions with the nominal baseline only.
    baseline_only: bool = False

    # 'whole' scores regret on all target points. 'plume' scores it on the threshold mask.
    # Survey choices use whole-grid forecasts in either case.
    regret_region: str = 'whole'
    # Also plot the truth-defined plume region (crosses) on the forecast-vs-realized figure.
    forecast_show_plume_region: bool = False
    # Draw score bars and forecast-vs-realized plots for the single reference field's noise repeats.
    # Off by default: the cohort versions show the same comparisons across fields.
    reference_score_figures: bool = False
    # Save rendered camera images alongside numerical outputs for sweep cases.
    save_camera_images: bool = False


def overrides(pairs):
    """Parse key=value Settings overrides; values are JSON where possible, otherwise strings."""
    result = {}
    for pair in pairs:
        key, _, value = pair.partition('=')
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        result[key] = tuple(parsed) if isinstance(parsed, list) else parsed
    return result
