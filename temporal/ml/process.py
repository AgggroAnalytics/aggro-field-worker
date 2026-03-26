"""
ML analytics: embedded pipeline from ml_from_ml_guy (predictors + models under temporal/ml/models/).
Maps results to worker DTOs aligned with ml_from_ml_guy outputs.
"""
from __future__ import annotations

import sys
from datetime import date, datetime

from temporal.dto.workflow_dto import (
    ForecastDTO,
    MlBatchRequestDTO,
    MlBatchResponseDTO,
    MlRequestDTO,
    MlWorkerResponseDTO,
    StressScoresDTO,
    TimeseriesRowDTO,
)
from temporal.ml.embedded.contracts import FieldBatch, TileTimeseries, TimeseriesRow
from temporal.ml.embedded.predictors import M0Predictor, M1Predictor, M2Predictor
from temporal.ml.embedded.schemas import M0TileResultDTO, M1TileResultDTO, M2TileResultDTO

_M0 = M0Predictor()
_M1 = M1Predictor()
_M2 = M2Predictor()


def _parse_date(s: str) -> date:
    return datetime.strptime(s[:10], "%Y-%m-%d").date()


def _clamp_int(v: float, lo: int = 0, hi: int = 100) -> int:
    return max(lo, min(hi, int(round(v))))


def _rows_to_tile_timeseries(field_id: str, tile_id: str, rows: list[TimeseriesRowDTO]) -> TileTimeseries:
    internal: list[TimeseriesRow] = []
    for r in rows:
        internal.append(
            TimeseriesRow(
                tile_id=str(r.tile_id),
                date=_parse_date(r.date),
                ndvi=r.ndvi,
                ndmi=r.ndmi,
                ndre=r.ndre,
                gndvi=r.gndvi,
                msavi=r.msavi,
                nbr2=r.nbr2,
                bare_soil_index=r.bare_soil_index,
                valid_pixel_ratio=r.valid_pixel_ratio,
                vv=r.vv,
                vh=r.vh,
                precipitation_mm_7d=r.precipitation_mm_7d,
                precipitation_mm_3d=r.precipitation_mm_3d,
                precipitation_mm_30d=r.precipitation_mm_30d,
                temperature_c_mean=r.temperature_c_mean,
                dry_days=r.dry_days,
            )
        )
    return TileTimeseries(tile_id=str(tile_id), field_id=str(field_id), rows=internal)


def _m0_to_worker(r: M0TileResultDTO, field_id, tile_id) -> MlWorkerResponseDTO:
    return MlWorkerResponseDTO(
        module="m0",
        field_id=field_id,
        tile_id=tile_id,
        degradation_score=r.degradation_score,
        degradation_class=r.degradation_class,
        trend=r.trend,
        alert_level=r.alert_level,
        forecast=(
            ForecastDTO(
                horizon_days=r.forecast.horizon_days,
                projected_score=r.forecast.projected_score,
                confidence=r.forecast.confidence,
                direction=r.forecast.direction,
            )
            if r.forecast is not None
            else None
        ),
        explanations=list(r.explanations),
    )


def _m1_to_worker(r: M1TileResultDTO, field_id, tile_id) -> MlWorkerResponseDTO:
    return MlWorkerResponseDTO(
        module="m1",
        field_id=field_id,
        tile_id=tile_id,
        health_score=r.health_score,
        stress_score_total=r.stress_score_total,
        stress_scores=StressScoresDTO(
            water_stress=r.stress_scores.water_stress,
            vegetation_activity_drop=r.stress_scores.vegetation_activity_drop,
            heterogeneity_growth=r.stress_scores.heterogeneity_growth,
        ),
        trend=r.trend,
        alert_level=r.alert_level,
        forecast=(
            ForecastDTO(
                horizon_days=r.forecast.horizon_days,
                projected_score=r.forecast.projected_score,
                confidence=r.forecast.confidence,
                direction=r.forecast.direction,
            )
            if r.forecast is not None
            else None
        ),
        explanations=list(r.explanations),
    )


def _m2_to_worker(
    r: M2TileResultDTO,
    field_id,
    tile_id,
) -> MlWorkerResponseDTO:
    return MlWorkerResponseDTO(
        module="m2",
        field_id=field_id,
        tile_id=tile_id,
        irrigation_status=r.irrigation_status,
        irrigation_events_detected=r.irrigation_events_detected,
        water_balance_risk=r.water_balance_risk,
        confidence=float(r.confidence) / 100.0,
        trend=r.trend,
        alert_level=r.alert_level,
        forecast=(
            ForecastDTO(
                horizon_days=r.forecast.horizon_days,
                projected_score=r.forecast.projected_score,
                confidence=r.forecast.confidence,
                direction=r.forecast.direction,
            )
            if r.forecast is not None
            else None
        ),
        explanations=list(r.explanations),
    )


def _run_embedded(module: str, request: MlRequestDTO) -> MlWorkerResponseDTO:
    batch = FieldBatch(module=module, field_id=str(request.field_id), tiles=[_rows_to_tile_timeseries(str(request.field_id), str(request.tile_id), request.timeseries)])

    if module == "m0":
        out = _M0.predict_tiles(batch)[0]
        assert isinstance(out, M0TileResultDTO)
        return _m0_to_worker(out, request.field_id, request.tile_id)
    if module == "m1":
        out = _M1.predict_tiles(batch)[0]
        assert isinstance(out, M1TileResultDTO)
        return _m1_to_worker(out, request.field_id, request.tile_id)
    if module == "m2":
        out = _M2.predict_tiles(batch)[0]
        assert isinstance(out, M2TileResultDTO)
        return _m2_to_worker(out, request.field_id, request.tile_id)

    return MlWorkerResponseDTO(
        module=module or "unknown",
        field_id=request.field_id,
        tile_id=request.tile_id,
        error=f"unknown module: {module}",
    )


def process_ml(request: MlRequestDTO) -> MlWorkerResponseDTO:
    """
    Runs the requested ML module (m0/m1/m2) on the tile's timeseries.
    Uses the same predictors + optional .joblib models as ml_from_ml_guy.
    """
    module = request.module
    print(
        f"[ml-activity] job module={module} field_id={request.field_id} tile_id={request.tile_id} started",
        file=sys.stderr,
        flush=True,
    )
    res = _run_embedded(module, request)
    print(
        f"[ml-activity] job module={module} field_id={request.field_id} done",
        file=sys.stderr,
        flush=True,
    )
    return res


def process_ml_batch(request: MlBatchRequestDTO) -> MlBatchResponseDTO:
    """Runs the requested ML module on all tiles in the batch."""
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
