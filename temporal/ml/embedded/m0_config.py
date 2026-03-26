"""
M0 configuration — heuristic thresholds (from ml_from_ml_guy).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class M0Config:
    ndvi_healthy_threshold: float = 0.35
    ndvi_bare_threshold: float = 0.05
    ndvi_p10_weight: float = 0.6

    bsi_low_threshold: float = 0.05
    bsi_high_threshold: float = 0.40

    trend_improving_threshold: float = 0.0008
    trend_stable_upper: float = 0.0008
    trend_stable_lower: float = -0.0008
    trend_degrading_threshold: float = -0.0008
    trend_score_zero_slope: float = 0.001
    trend_score_max_slope: float = -0.003

    dry_days_low: int = 2
    dry_days_high: int = 6
    precip_30d_adequate: float = 30.0
    precip_30d_dry: float = 8.0
    ndmi_moist: float = 0.15
    ndmi_dry: float = -0.10

    min_valid_obs: int = 3
    min_vpr: float = 0.5

    weight_ndvi: float = 0.40
    weight_bsi: float = 0.25
    weight_trend: float = 0.20
    weight_drought: float = 0.15

    class_thresholds: dict[str, int] = field(
        default_factory=lambda: {
            "none": 25,
            "mild": 50,
            "moderate": 75,
        }
    )
    alert_thresholds: dict[str, int] = field(
        default_factory=lambda: {
            "none": 20,
            "low": 45,
            "medium": 70,
        }
    )

    explanation_trigger: int = 55

    def validate(self) -> None:
        total = self.weight_ndvi + self.weight_bsi + self.weight_trend + self.weight_drought
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"M0Config weights must sum to 1.0, got {total:.4f}")


DEFAULT_CONFIG = M0Config()
