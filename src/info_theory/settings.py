"""Compose the domain, observations, inference, and evaluation settings."""

from dataclasses import dataclass
from decimal import Decimal

from info_theory.evaluation.settings import EvaluationSettings
from info_theory.fields.settings import DomainSettings
from info_theory.inference.settings import InferenceSettings
from info_theory.observations.settings import ObservationSettings


@dataclass(frozen=True)
class Settings(DomainSettings, ObservationSettings, InferenceSettings, EvaluationSettings):
    """Experiment settings with a flat schema for overrides and saved snapshots."""

    @classmethod
    def from_snapshot(cls, values):
        """Read saved settings from before or after the per-sensor variance split."""
        values = dict(values)
        # Runs saved before these settings existed used the zero-mean SE prior and Laplace outlines.
        values.setdefault('gp_prior', 'configured')
        values.setdefault('outline_approximation', 'laplace')
        # Configured-prior settings were named gp_* before 2026-12-06.
        renamed = {'gp_signal_sd': 'prior_configured_signal_sd',
                   'gp_horizontal_length_scale_m': 'prior_configured_horizontal_length_scale_m',
                   'gp_vertical_length_scale_m': 'prior_configured_vertical_length_scale_m',
                   'gp_d0_lower_bounds': 'prior_configured_d0_fit_lower_bounds',
                   'gp_d0_upper_bounds': 'prior_configured_d0_fit_upper_bounds'}
        for old, new in renamed.items():
            if old in values:
                values[new] = values.pop(old)
        # Removed 2026-12-07: d0 is no longer conditioned on, only used to fit hyperparameters ('d0_fit').
        for removed in ('fit_gp_from_d0', 'prior_d0_adaptation'):
            values.pop(removed, None)
        legacy = {
            'probe_noise_sd': ('surface', 'winch', 'd0', 'grid'),
            'camera_detection_noise_sd': ('camera',),
            'camera_brightness_noise_sd': ('camera_brightness',),
        }
        for key, sensors in legacy.items():
            if key in values:
                variance = float(Decimal(str(values.pop(key))) ** 2)
                for sensor in sensors:
                    values.setdefault(f'measurement_noise_variance_{sensor}', variance)
        return cls(**values)
