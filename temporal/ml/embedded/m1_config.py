"""
M1 Configuration (from ml_from_ml_guy).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class M1Config:
    ndvi_healthy: float = 0.40
    ndvi_stressed: float = 0.15

    ndmi_stress_threshold: float = 0.05
    ndmi_no_stress: float = 0.25

    activity_drop_trend: float = -0.001

    heterogeneity_low: float = 0.05
    heterogeneity_high: float = 0.20

    alert_thresholds: dict | None = None

    def __post_init__(self):
        if self.alert_thresholds is None:
            self.alert_thresholds = {"none": 20, "low": 45, "medium": 70}


DEFAULT_CONFIG = M1Config()
