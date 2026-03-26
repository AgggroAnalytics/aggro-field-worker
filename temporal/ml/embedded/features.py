"""
Feature extraction for ML modules (from ml_from_ml_guy).
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from temporal.ml.embedded.contracts import TileFeatureRow, TileTimeseries

logger = logging.getLogger(__name__)

MIN_OBS_FOR_TREND = 3


def _safe_mean(values: list[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def _safe_min(values: list[float]) -> Optional[float]:
    return float(np.min(values)) if values else None


def _safe_max(values: list[float]) -> Optional[float]:
    return float(np.max(values)) if values else None


def _safe_std(values: list[float]) -> Optional[float]:
    return float(np.std(values, ddof=0)) if len(values) >= 2 else None


def _safe_percentile(values: list[float], q: float) -> Optional[float]:
    return float(np.percentile(values, q)) if values else None


def _linear_trend(day_offsets: list[float], values: list[float]) -> Optional[float]:
    if len(values) < MIN_OBS_FOR_TREND:
        return None
    try:
        from scipy.stats import linregress

        slope, _, _, _, _ = linregress(day_offsets, values)
        return float(slope)
    except Exception as e:
        logger.debug("linregress failed: %s", e)
        return None


def extract_features(ts: TileTimeseries) -> TileFeatureRow:
    rows = sorted(ts.rows, key=lambda r: r.date)
    n = len(rows)

    if n == 0:
        return TileFeatureRow(
            tile_id=ts.tile_id,
            field_id=ts.field_id,
            valid_obs_count=0,
        )

    base_date = rows[0].date
    day_offsets: list[float] = [(r.date - base_date).days for r in rows]
    span_days = day_offsets[-1] if day_offsets else 0

    ndvi_pairs = [(day_offsets[i], r.ndvi) for i, r in enumerate(rows) if r.ndvi is not None]
    ndvi_days, ndvi_vals = zip(*ndvi_pairs) if ndvi_pairs else ([], [])
    ndvi_vals = list(ndvi_vals)
    ndvi_days = list(ndvi_days)

    msavi_vals = [r.msavi for r in rows if r.msavi is not None]

    bsi_pairs = [(day_offsets[i], r.bare_soil_index) for i, r in enumerate(rows) if r.bare_soil_index is not None]
    bsi_days, bsi_vals = zip(*bsi_pairs) if bsi_pairs else ([], [])
    bsi_vals = list(bsi_vals)
    bsi_days = list(bsi_days)

    ndmi_vals = [r.ndmi for r in rows if r.ndmi is not None]

    vv_pairs = [(day_offsets[i], r.vv) for i, r in enumerate(rows) if r.vv is not None]
    vv_days, vv_vals = zip(*vv_pairs) if vv_pairs else ([], [])
    vv_vals = list(vv_vals)
    vv_days = list(vv_days)

    vh_vals = [r.vh for r in rows if r.vh is not None]

    vv_vh_ratios = [
        r.vv - r.vh
        for r in rows
        if r.vv is not None and r.vh is not None
    ]

    def _last_valid(attr: str):
        for r in reversed(rows):
            v = getattr(r, attr, None)
            if v is not None:
                return v
        return None

    precip_7d_last = _last_valid("precipitation_mm_7d")
    precip_30d_last = _last_valid("precipitation_mm_30d")
    dry_days_last = _last_valid("dry_days")
    temp_vals = [r.temperature_c_mean for r in rows if r.temperature_c_mean is not None]

    vpr_vals = [r.valid_pixel_ratio for r in rows if r.valid_pixel_ratio is not None]
    valid_obs_count = len(ndvi_vals)

    return TileFeatureRow(
        tile_id=ts.tile_id,
        field_id=ts.field_id,
        ndvi_mean=_safe_mean(ndvi_vals),
        ndvi_min=_safe_min(ndvi_vals),
        ndvi_max=_safe_max(ndvi_vals),
        ndvi_std=_safe_std(ndvi_vals),
        ndvi_p10=_safe_percentile(ndvi_vals, 10),
        ndvi_p90=_safe_percentile(ndvi_vals, 90),
        ndvi_trend=_linear_trend(ndvi_days, ndvi_vals),
        msavi_mean=_safe_mean(msavi_vals),
        msavi_min=_safe_min(msavi_vals),
        bsi_mean=_safe_mean(bsi_vals),
        bsi_max=_safe_max(bsi_vals),
        bsi_trend=_linear_trend(bsi_days, bsi_vals),
        ndmi_mean=_safe_mean(ndmi_vals),
        ndmi_min=_safe_min(ndmi_vals),
        vv_mean=_safe_mean(vv_vals),
        vv_std=_safe_std(vv_vals),
        vv_trend=_linear_trend(vv_days, vv_vals),
        vh_mean=_safe_mean(vh_vals),
        vv_vh_ratio_mean=_safe_mean(vv_vh_ratios),
        precip_7d_last=float(precip_7d_last) if precip_7d_last is not None else None,
        precip_30d_last=float(precip_30d_last) if precip_30d_last is not None else None,
        dry_days_last=int(dry_days_last) if dry_days_last is not None else None,
        temp_mean=_safe_mean(temp_vals),
        valid_obs_count=valid_obs_count,
        valid_pixel_ratio_mean=_safe_mean(vpr_vals),
        obs_span_days=int(span_days),
    )
