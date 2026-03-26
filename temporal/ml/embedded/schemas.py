"""
Result DTOs aligned with ml_from_ml_guy API schemas.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field


DegradationClass = Literal["none", "mild", "moderate", "severe"]
TrendValue = Literal["improving", "stable", "degrading"]
AlertLevel = Literal["none", "low", "medium", "high"]


class ForecastDTO(BaseModel):
    horizon_days: int = 14
    projected_score: Annotated[int, Field(ge=0, le=100)]
    confidence: Annotated[int, Field(ge=0, le=100)]
    direction: TrendValue


class M0TileResultDTO(BaseModel):
    module: Literal["m0"] = "m0"
    field_id: str
    tile_id: str

    degradation_score: Annotated[int, Field(ge=0, le=100)]
    degradation_class: DegradationClass
    trend: TrendValue
    alert_level: AlertLevel
    explanations: list[str] = Field(default_factory=list)
    forecast: ForecastDTO | None = None


class StressScoresDTO(BaseModel):
    water_stress: Annotated[int, Field(ge=0, le=100)]
    vegetation_activity_drop: Annotated[int, Field(ge=0, le=100)]
    heterogeneity_growth: Annotated[int, Field(ge=0, le=100)]


class M1TileResultDTO(BaseModel):
    module: Literal["m1"] = "m1"
    field_id: str
    tile_id: str

    health_score: Annotated[int, Field(ge=0, le=100)]
    stress_score_total: Annotated[int, Field(ge=0, le=100)]
    stress_scores: StressScoresDTO
    trend: TrendValue
    alert_level: AlertLevel
    explanations: list[str] = Field(default_factory=list)
    forecast: ForecastDTO | None = None


IrrigationStatus = Literal["irrigated", "rainfed", "unknown"]
WaterBalanceRisk = Literal["low", "medium", "high", "critical"]


class M2TileResultDTO(BaseModel):
    module: Literal["m2"] = "m2"
    field_id: str
    tile_id: str

    irrigation_status: IrrigationStatus
    confidence: Annotated[int, Field(ge=0, le=100)]
    irrigation_events_detected: int = Field(ge=0)
    water_balance_risk: WaterBalanceRisk
    trend: TrendValue
    alert_level: AlertLevel
    explanations: list[str] = Field(default_factory=list)
    forecast: ForecastDTO | None = None


TileResultDTO = M0TileResultDTO | M1TileResultDTO | M2TileResultDTO
