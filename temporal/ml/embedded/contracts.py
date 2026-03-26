"""
Internal data contracts for ML feature pipeline (from ml_from_ml_guy).
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TimeseriesRow:
    """One temporal observation for a tile."""

    tile_id: str
    date: datetime.date

    ndvi: Optional[float] = None
    ndmi: Optional[float] = None
    ndre: Optional[float] = None
    gndvi: Optional[float] = None
    msavi: Optional[float] = None
    nbr2: Optional[float] = None
    bare_soil_index: Optional[float] = None
    valid_pixel_ratio: Optional[float] = None

    vv: Optional[float] = None
    vh: Optional[float] = None

    precipitation_mm_7d: Optional[float] = None
    precipitation_mm_3d: Optional[float] = None
    precipitation_mm_30d: Optional[float] = None
    temperature_c_mean: Optional[float] = None
    dry_days: Optional[int] = None


@dataclass
class TileTimeseries:
    """Full timeseries for one tile."""

    tile_id: str
    field_id: str
    rows: list[TimeseriesRow] = field(default_factory=list)

    def valid_ndvi_count(self) -> int:
        return sum(1 for r in self.rows if r.ndvi is not None)

    def date_range(self) -> tuple[datetime.date, datetime.date] | None:
        dates = [r.date for r in self.rows]
        if not dates:
            return None
        return min(dates), max(dates)


@dataclass
class FieldBatch:
    """Batch of tiles for one field."""

    module: str
    field_id: str
    tiles: list[TileTimeseries] = field(default_factory=list)


@dataclass
class TileFeatureRow:
    """Extracted features from a tile's timeseries."""

    tile_id: str
    field_id: str

    ndvi_mean: Optional[float] = None
    ndvi_min: Optional[float] = None
    ndvi_max: Optional[float] = None
    ndvi_std: Optional[float] = None
    ndvi_p10: Optional[float] = None
    ndvi_p90: Optional[float] = None
    ndvi_trend: Optional[float] = None

    msavi_mean: Optional[float] = None
    msavi_min: Optional[float] = None

    bsi_mean: Optional[float] = None
    bsi_max: Optional[float] = None
    bsi_trend: Optional[float] = None

    ndmi_mean: Optional[float] = None
    ndmi_min: Optional[float] = None

    vv_mean: Optional[float] = None
    vv_std: Optional[float] = None
    vv_trend: Optional[float] = None
    vh_mean: Optional[float] = None
    vv_vh_ratio_mean: Optional[float] = None

    precip_7d_last: Optional[float] = None
    precip_30d_last: Optional[float] = None
    dry_days_last: Optional[int] = None
    temp_mean: Optional[float] = None

    valid_obs_count: int = 0
    valid_pixel_ratio_mean: Optional[float] = None
    obs_span_days: Optional[int] = None
