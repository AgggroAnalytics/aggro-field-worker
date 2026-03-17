"""
ML analytics (stub): same logic as ml-worker-service.
Input: module (m0/m1/m2), field_id, tile_id, timeseries → module-specific scores.
"""
from __future__ import annotations

import hashlib
import random
import sys

from temporal.dto.dto import (
    MlBatchRequestDTO,
    MlBatchResponseDTO,
    MlRequestDTO,
    MlWorkerResponseDTO,
    StressScoresDTO,
    TimeseriesRowDTO,
)


def _tile_rng(tile_id: str | bytes) -> random.Random:
    """Deterministic per-tile RNG so results are stable across reruns."""
    seed = hashlib.md5(str(tile_id).encode() if isinstance(tile_id, str) else tile_id).hexdigest()
    return random.Random(seed)


def _ts_stats(timeseries: list[TimeseriesRowDTO]) -> dict[str, float | None]:
    """Summary stats from timeseries rows."""
    ndvis = [r.ndvi for r in timeseries if r.ndvi is not None]
    ndmis = [r.ndmi for r in timeseries if r.ndmi is not None]
    bsis = [r.bare_soil_index for r in timeseries if r.bare_soil_index is not None]
    precips = [r.precipitation_mm_7d for r in timeseries if r.precipitation_mm_7d is not None]
    temps = [r.temperature_c_mean for r in timeseries if r.temperature_c_mean is not None]

    def _mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    def _trend(xs: list[float]) -> float:
        if len(xs) < 2:
            return 0.0
        return float(xs[-1] - xs[0])

    return {
        "ndvi_mean": _mean(ndvis),
        "ndvi_trend": _trend(ndvis),
        "ndmi_mean": _mean(ndmis),
        "bsi_mean": _mean(bsis),
        "precip_mean": _mean(precips),
        "temp_mean": _mean(temps),
        "n_obs": len(timeseries),
    }


def _clamp(v: float, lo: float = 0, hi: float = 100) -> int:
    return max(int(lo), min(int(hi), int(round(v))))


def _run_m0(request: MlRequestDTO) -> MlWorkerResponseDTO:
    """Pasture degradation: scores from NDVI trend and bare soil index."""
    rng = _tile_rng(str(request.tile_id))
    s = _ts_stats(request.timeseries)
    ndvi = s["ndvi_mean"] if s["ndvi_mean"] is not None else 0.5
    bsi = s["bsi_mean"] if s["bsi_mean"] is not None else 0.0
    trend = s["ndvi_trend"] if s["ndvi_trend"] is not None else 0.0

    base_deg = (1.0 - ndvi) * 60 + max(0, bsi) * 40 + max(0, -trend) * 80
    deg_score = _clamp(base_deg + rng.gauss(0, 8))
    veg_loss = _clamp((1.0 - ndvi) * 80 + rng.gauss(0, 6))
    bare_exp = _clamp(max(0, bsi + 0.2) * 100 + rng.gauss(0, 7))
    het_score = _clamp(rng.gauss(45, 15))

    if deg_score < 25:
        level, alert = "low", "low"
    elif deg_score < 50:
        level, alert = "low", "low"
    elif deg_score < 70:
        level, alert = "moderate", "warning"
    else:
        level, alert = "high", "high"
    trend_dir = "degrading" if trend < -0.03 else ("improving" if trend > 0.03 else "stable")

    return MlWorkerResponseDTO(
        module="m0",
        field_id=request.field_id,
        tile_id=request.tile_id,
        degradation_score=deg_score,
        degradation_level=level,
        trend=trend_dir,
        vegetation_cover_loss_score=veg_loss,
        bare_soil_expansion_score=bare_exp,
        heterogeneity_score=het_score,
        alert_level=alert,
        explanations=[],
    )


def _run_m1(request: MlRequestDTO) -> MlWorkerResponseDTO:
    """Health & stress: scores from NDVI, NDMI, precipitation."""
    rng = _tile_rng(str(request.tile_id))
    s = _ts_stats(request.timeseries)
    ndvi = s["ndvi_mean"] if s["ndvi_mean"] is not None else 0.5
    ndmi = s["ndmi_mean"] if s["ndmi_mean"] is not None else 0.0
    precip = s["precip_mean"] if s["precip_mean"] is not None else 5.0
    trend = s["ndvi_trend"] if s["ndvi_trend"] is not None else 0.0

    health = _clamp(ndvi * 100 + rng.gauss(0, 8))
    water_stress = _clamp((0.3 - ndmi) * 120 + max(0, 5 - precip) * 3 + rng.gauss(0, 7))
    veg_drop = _clamp(max(0, -trend) * 200 + rng.gauss(0, 8))
    het_growth = _clamp(rng.gauss(30, 12))
    stress_total = _clamp((water_stress + veg_drop + het_growth) / 3 + rng.gauss(0, 5))

    if health >= 70:
        alert = "low"
    elif health >= 40:
        alert = "warning"
    else:
        alert = "high"
    trend_dir = "worsening" if trend < -0.03 else ("improving" if trend > 0.03 else "stable")

    return MlWorkerResponseDTO(
        module="m1",
        field_id=request.field_id,
        tile_id=request.tile_id,
        health_score=health,
        stress_score_total=stress_total,
        stress_scores=StressScoresDTO(
            water_stress=water_stress,
            vegetation_activity_drop=veg_drop,
            heterogeneity_growth=het_growth,
        ),
        alert_level=alert,
        trend=trend_dir,
        explanations=[],
    )


def _run_m2(request: MlRequestDTO) -> MlWorkerResponseDTO:
    """Irrigation & water use: from NDMI and precipitation."""
    rng = _tile_rng(str(request.tile_id))
    s = _ts_stats(request.timeseries)
    ndmi = s["ndmi_mean"] if s["ndmi_mean"] is not None else 0.0
    precip = s["precip_mean"] if s["precip_mean"] is not None else 5.0
    ndvi = s["ndvi_mean"] if s["ndvi_mean"] is not None else 0.5

    is_irrigated = ndmi > 0.05 and ndvi > 0.4
    confidence = _clamp(60 + (ndmi * 80) + rng.gauss(0, 8)) / 100
    confidence = round(min(0.99, max(0.3, confidence)), 2)

    under_risk = _clamp(max(0, 0.2 - ndmi) * 200 + max(0, 3 - precip) * 5 + rng.gauss(0, 8))
    over_risk = _clamp(max(0, ndmi - 0.3) * 100 + max(0, precip - 20) * 2 + rng.gauss(0, 6))
    uniformity = _clamp(50 + ndvi * 30 + rng.gauss(0, 12))

    if under_risk > 60:
        status = "under_irrigation_risk"
    elif over_risk > 60:
        status = "over_irrigated"
    else:
        status = "balanced"

    return MlWorkerResponseDTO(
        module="m2",
        field_id=request.field_id,
        tile_id=request.tile_id,
        is_irrigated=is_irrigated,
        confidence=confidence,
        water_balance_status=status,
        under_irrigation_risk_score=under_risk,
        over_irrigation_risk_score=over_risk,
        uniformity_score=uniformity,
        explanations=[],
    )


def process_ml(request: MlRequestDTO) -> MlWorkerResponseDTO:
    """
    Runs the requested ML module (m0/m1/m2) on the tile's timeseries.
    Returns module-specific scores in MlWorkerResponseDTO.
    """
    module = request.module
    print(
        f"[ml-activity] job module={module} field_id={request.field_id} tile_id={request.tile_id} started",
        file=sys.stderr,
        flush=True,
    )
    if module == "m0":
        res = _run_m0(request)
    elif module == "m1":
        res = _run_m1(request)
    elif module == "m2":
        res = _run_m2(request)
    else:
        print(f"[ml-activity] job module={module!r} unknown", file=sys.stderr, flush=True)
        res = MlWorkerResponseDTO(
            module=module or "unknown",
            field_id=request.field_id,
            tile_id=request.tile_id,
            error=f"unknown module: {module}",
        )
    print(
        f"[ml-activity] job module={module} field_id={request.field_id} done",
        file=sys.stderr,
        flush=True,
    )
    return res


def process_ml_batch(request: MlBatchRequestDTO) -> MlBatchResponseDTO:
    """
    Runs the requested ML module (m0/m1/m2) on all tiles in the batch.
    Returns one MlWorkerResponseDTO per tile.
    """
    module = request.module
    results: list[MlWorkerResponseDTO] = []
    for item in request.tile_timeseries:
        single = MlRequestDTO(
            module=module,
            field_id=request.field_id,
            tile_id=item.tile_id,
            timeseries=item.timeseries,
        )
        results.append(process_ml(single))
    print(
        f"[ml-activity] batch module={module} field_id={request.field_id} tiles={len(results)} done",
        file=sys.stderr,
        flush=True,
    )
    return MlBatchResponseDTO(
        module=module,
        field_id=request.field_id,
        results=results,
    )
