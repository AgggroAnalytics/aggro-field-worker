"""
M2 Configuration (from ml_from_ml_guy).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class M2Config:
    ndmi_irrigation_spike: float = 0.08

    vv_wet_threshold: float = -10.0

    precip_7d_rain_gate: float = 15.0

    precip_30d_low: float = 15.0
    precip_30d_adequate: float = 40.0

    alert_thresholds: dict | None = None

    def __post_init__(self):
        if self.alert_thresholds is None:
            self.alert_thresholds = {"none": 20, "low": 45, "medium": 70}


DEFAULT_CONFIG = M2Config()
