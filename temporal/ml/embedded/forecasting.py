"""
Short-horizon score forecasting via OLS trend extrapolation.
"""
from __future__ import annotations

from temporal.ml.embedded.schemas import ForecastDTO


def _clamp(v: float) -> int:
    return max(0, min(100, int(round(v))))


def project_score(
    current_score: int,
    slope_per_score_day: float | None,
    horizon_days: int = 14,
    obs_count: int = 0,
    r_squared: float | None = None,
    precip_bonus: int = 0,
) -> ForecastDTO:
    """Project a module score forward using OLS linear extrapolation."""
    if slope_per_score_day is None or obs_count < 3:
        return ForecastDTO(
            horizon_days=horizon_days,
            projected_score=current_score,
            confidence=max(10, min(20, obs_count * 5)),
            direction="stable",
        )

    delta = slope_per_score_day * horizon_days
    projected = _clamp(current_score + delta)

    base = 20
    data_bonus = min(60, obs_count * 4)
    fit_bonus = 20 if (r_squared is not None and r_squared >= 0.5) else 0
    confidence = _clamp(base + data_bonus + fit_bonus + precip_bonus)

    if projected > current_score + 2:
        direction: str = "improving"
    elif projected < current_score - 2:
        direction = "degrading"
    else:
        direction = "stable"

    return ForecastDTO(
        horizon_days=horizon_days,
        projected_score=projected,
        confidence=confidence,
        direction=direction,  # type: ignore[arg-type]
    )
