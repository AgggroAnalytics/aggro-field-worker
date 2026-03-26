"""
M0/M1/M2 predictors — ported from ml_from_ml_guy (same behavior + model paths).
"""
from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from temporal.ml.embedded.contracts import FieldBatch, TileFeatureRow, TileTimeseries
from temporal.ml.embedded.features import extract_features
from temporal.ml.embedded.m0_config import DEFAULT_CONFIG as M0_DEFAULT_CONFIG
from temporal.ml.embedded.m0_config import M0Config
from temporal.ml.embedded.m0_heuristics import (
    _assign_alert,
    _assign_class,
    _assign_trend,
    score_degradation,
)
from temporal.ml.embedded.m1_config import DEFAULT_CONFIG as M1_DEFAULT_CONFIG
from temporal.ml.embedded.m1_config import M1Config
from temporal.ml.embedded.m2_config import DEFAULT_CONFIG as M2_DEFAULT_CONFIG
from temporal.ml.embedded.m2_config import M2Config
from temporal.ml.embedded.forecasting import project_score
from temporal.ml.embedded.schemas import (
    ForecastDTO,
    M0TileResultDTO,
    M1TileResultDTO,
    M2TileResultDTO,
    StressScoresDTO,
    TileResultDTO,
)

logger = logging.getLogger(__name__)

# temporal/ml/embedded/predictors.py → temporal/ml/models/
_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
_M0_MODEL_PATH = _MODELS_DIR / "m0_xgb.joblib"
_M1_HEALTH_PATH = _MODELS_DIR / "m1_health.joblib"
_M1_STRESS_PATH = _MODELS_DIR / "m1_stress.joblib"
_M2_MODEL_PATH = _MODELS_DIR / "m2_irrigation.joblib"


def _load_model_artifact(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        import joblib

        artifact = joblib.load(path)
        logger.info("ML: loaded model from %s", path)
        return artifact
    except Exception as exc:
        logger.warning("ML: failed to load model from %s: %s", path, exc)
        return None


def _feat_to_vector(feat: TileFeatureRow, feature_cols: list[str], medians: dict) -> np.ndarray:
    feat_dict = {k: v for k, v in asdict(feat).items() if k not in ("tile_id", "field_id")}
    values = []
    for col in feature_cols:
        v = feat_dict.get(col)
        if v is None:
            v = medians.get(col, 0.0)
        values.append(float(v))
    return np.array(values, dtype=np.float32).reshape(1, -1)


class M0Predictor:
    module_id = "m0"

    def __init__(self, config: M0Config | None = None) -> None:
        self.config = config or M0_DEFAULT_CONFIG
        self.config.validate()
        self._artifact: dict | None = _load_model_artifact(_M0_MODEL_PATH)

    def predict_tiles(self, batch: FieldBatch) -> list[TileResultDTO]:
        results: list[TileResultDTO] = []
        for tile_ts in batch.tiles:
            try:
                result = self._predict_one(tile_ts.tile_id, batch.field_id, tile_ts)
            except Exception as exc:
                logger.exception(
                    "M0: prediction failed for tile %s (field %s): %s",
                    tile_ts.tile_id,
                    batch.field_id,
                    exc,
                )
                result = self._fallback_result(tile_ts.tile_id, batch.field_id)
            results.append(result)
        return results

    def _predict_one(self, tile_id: str, field_id: str, tile_ts: Any) -> M0TileResultDTO:
        feat: TileFeatureRow = extract_features(tile_ts)

        if self._artifact is not None:
            degradation_score = self._model_score(feat)
            explanations = self._model_explanations(feat, degradation_score)
        else:
            scores = score_degradation(feat, self.config)
            degradation_score = scores.degradation_score
            explanations = scores.explanations

        trend = _assign_trend(feat, self.config)
        degradation_class = _assign_class(degradation_score, self.config)
        alert_level = _assign_alert(degradation_score, self.config)

        return M0TileResultDTO(
            module="m0",
            field_id=field_id,
            tile_id=tile_id,
            degradation_score=degradation_score,
            degradation_class=degradation_class,  # type: ignore[arg-type]
            trend=trend,  # type: ignore[arg-type]
            alert_level=alert_level,  # type: ignore[arg-type]
            explanations=explanations,
            forecast=project_score(
                current_score=degradation_score,
                slope_per_score_day=(-feat.ndvi_trend * 400) if feat.ndvi_trend is not None else None,
                horizon_days=14,
                obs_count=feat.valid_obs_count,
            ),
        )

    def _model_score(self, feat: TileFeatureRow) -> int:
        artifact = self._artifact
        assert artifact is not None
        try:
            X = _feat_to_vector(
                feat,
                artifact["feature_cols"],
                artifact.get("train_medians", {}),
            )
            prob = float(artifact["model"].predict_proba(X)[0, 1])
            return max(0, min(100, int(round(prob * 100))))
        except Exception as exc:
            logger.warning("M0: model inference failed (%s) — using heuristic", exc)
            scores = score_degradation(feat, self.config)
            return scores.degradation_score

    def _model_explanations(self, feat: TileFeatureRow, score: int) -> list[str]:
        explanations: list[str] = []
        if feat.ndvi_mean is not None and feat.ndvi_mean < self.config.ndvi_bare_threshold:
            explanations.append(f"Очень низкий NDVI (среднее={feat.ndvi_mean:.2f})")
        if feat.bsi_mean is not None and feat.bsi_mean > self.config.bsi_high_threshold:
            explanations.append(f"Высокий индекс голого грунта (BSI={feat.bsi_mean:.2f})")
        if feat.ndvi_trend is not None and feat.ndvi_trend < self.config.trend_degrading_threshold:
            explanations.append(f"Снижающийся тренд NDVI ({feat.ndvi_trend:.5f}/день)")
        if score >= 75:
            explanations.append("Высокий риск деградации по модели")
        return explanations

    @staticmethod
    def _fallback_result(tile_id: str, field_id: str) -> M0TileResultDTO:
        return M0TileResultDTO(
            module="m0",
            field_id=field_id,
            tile_id=tile_id,
            degradation_score=50,
            degradation_class="mild",
            trend="stable",
            alert_level="low",
            explanations=["Ошибка вычисления: недостаточно данных или некорректный формат тайла"],
        )


def _clamp(v: float) -> int:
    return max(0, min(100, int(round(v))))


def _linear(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return max(0.0, min(100.0, (value - low) / (high - low) * 100.0))


class M1Predictor:
    module_id = "m1"

    def __init__(self, config: M1Config | None = None) -> None:
        self.cfg = config or M1_DEFAULT_CONFIG
        self._health_artifact: dict | None = _load_model_artifact(_M1_HEALTH_PATH)
        self._stress_artifact: dict | None = _load_model_artifact(_M1_STRESS_PATH)

    def predict_tiles(self, batch: FieldBatch) -> list[TileResultDTO]:
        results: list[TileResultDTO] = []
        for tile_ts in batch.tiles:
            try:
                results.append(self._predict_one(tile_ts, batch.field_id))
            except Exception as exc:
                logger.exception("M1: prediction failed for tile %s: %s", tile_ts.tile_id, exc)
                results.append(self._fallback(tile_ts.tile_id, batch.field_id))
        return results

    def _predict_one(self, tile_ts: Any, field_id: str) -> M1TileResultDTO:
        feat = extract_features(tile_ts)
        cfg = self.cfg

        if feat.ndmi_mean is not None:
            ws_raw = _linear(
                cfg.ndmi_no_stress - feat.ndmi_mean,
                0.0,
                cfg.ndmi_no_stress - cfg.ndmi_stress_threshold,
            )
            water_stress = _clamp(ws_raw)
        else:
            water_stress = 50

        if feat.ndvi_trend is not None:
            vad_raw = _linear(
                cfg.activity_drop_trend - feat.ndvi_trend,
                0.0,
                cfg.activity_drop_trend - (-0.005),
            )
            vad_score = _clamp(vad_raw)
        else:
            vad_score = 50

        if feat.ndvi_std is not None:
            het_raw = _linear(feat.ndvi_std, cfg.heterogeneity_low, cfg.heterogeneity_high)
            het_score = _clamp(het_raw)
        else:
            het_score = 50

        use_model = self._health_artifact is not None and self._stress_artifact is not None

        if use_model:
            health_score = self._model_predict(self._health_artifact, feat)
            stress_total = self._model_predict(self._stress_artifact, feat)
        else:
            if feat.ndvi_mean is not None:
                health_raw = _linear(feat.ndvi_mean, cfg.ndvi_stressed, cfg.ndvi_healthy)
                health_score = _clamp(health_raw)
            else:
                health_score = 50
            stress_total = _clamp(0.4 * water_stress + 0.35 * vad_score + 0.25 * het_score)

        if feat.ndvi_trend is not None and feat.ndvi_trend > 0.0008:
            trend = "improving"
        elif feat.ndvi_trend is not None and feat.ndvi_trend < -0.0008:
            trend = "degrading"
        else:
            trend = "stable"

        t = cfg.alert_thresholds or {"none": 20, "low": 45, "medium": 70}
        if stress_total <= t["none"]:
            alert = "none"
        elif stress_total <= t["low"]:
            alert = "low"
        elif stress_total <= t["medium"]:
            alert = "medium"
        else:
            alert = "high"

        explanations: list[str] = []
        if water_stress > 60:
            explanations.append(f"Водный стресс (NDMI={feat.ndmi_mean:.2f})" if feat.ndmi_mean else "Водный стресс")
        if vad_score > 60:
            explanations.append(
                f"Снижение вегетационной активности (тренд NDVI={feat.ndvi_trend:.5f}/день)"
                if feat.ndvi_trend is not None
                else "Снижение вегетационной активности"
            )
        if het_score > 60:
            explanations.append(
                f"Рост пространственной неоднородности (std NDVI={feat.ndvi_std:.3f})"
                if feat.ndvi_std is not None
                else "Рост пространственной неоднородности"
            )

        return M1TileResultDTO(
            module="m1",
            field_id=field_id,
            tile_id=tile_ts.tile_id,
            health_score=health_score,
            stress_score_total=stress_total,
            stress_scores=StressScoresDTO(
                water_stress=water_stress,
                vegetation_activity_drop=vad_score,
                heterogeneity_growth=het_score,
            ),
            trend=trend,  # type: ignore[arg-type]
            alert_level=alert,  # type: ignore[arg-type]
            explanations=explanations,
            forecast=project_score(
                current_score=health_score,
                slope_per_score_day=(feat.ndvi_trend * 200) if feat.ndvi_trend is not None else None,
                horizon_days=14,
                obs_count=feat.valid_obs_count,
            ),
        )

    def _model_predict(self, artifact: dict, feat: TileFeatureRow) -> int:
        try:
            X = _feat_to_vector(
                feat,
                artifact["feature_cols"],
                artifact.get("train_medians", {}),
            )
            raw = float(artifact["model"].predict(X)[0])
            return _clamp(raw)
        except Exception as exc:
            logger.warning("M1: model inference failed (%s) — using 50 as fallback", exc)
            return 50

    @staticmethod
    def _fallback(tile_id: str, field_id: str) -> M1TileResultDTO:
        return M1TileResultDTO(
            module="m1",
            field_id=field_id,
            tile_id=tile_id,
            health_score=50,
            stress_score_total=50,
            stress_scores=StressScoresDTO(
                water_stress=50,
                vegetation_activity_drop=50,
                heterogeneity_growth=50,
            ),
            trend="stable",
            alert_level="low",
            explanations=["Ошибка вычисления: недостаточно данных"],
        )


NDMI_RISE_THRESHOLD = 0.08
PRECIP_GATE_MM = 5.0
MAX_GAP_DAYS = 10


def _clamp_m2(v: float) -> int:
    return max(0, min(100, int(round(v))))


def _linear_m2(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return max(0.0, min(100.0, (value - low) / (high - low) * 100.0))


def _count_irrigation_events(tile_ts: TileTimeseries) -> int:
    rows = sorted(tile_ts.rows, key=lambda r: r.date)
    events = 0
    for i in range(1, len(rows)):
        prev, curr = rows[i - 1], rows[i]
        if prev.ndmi is None or curr.ndmi is None:
            continue
        delta_days = (curr.date - prev.date).days
        if delta_days <= 0 or delta_days > MAX_GAP_DAYS:
            continue
        ndmi_rise = curr.ndmi - prev.ndmi
        precip = curr.precipitation_mm_7d if curr.precipitation_mm_7d is not None else 0.0
        if ndmi_rise > NDMI_RISE_THRESHOLD and precip < PRECIP_GATE_MM:
            events += 1
    return events


def _cumulative_dry_days(tile_ts: TileTimeseries) -> int:
    return sum(r.dry_days for r in tile_ts.rows if r.dry_days is not None)


def _calibrate_confidence(n_events: int, valid_obs_count: int) -> int:
    if valid_obs_count < 5:
        return 30
    if n_events == 0:
        return 40
    if n_events == 1:
        return 55
    return 75


class M2Predictor:
    module_id = "m2"

    def __init__(self, config: M2Config | None = None) -> None:
        self.cfg = config or M2_DEFAULT_CONFIG
        self._artifact: dict | None = _load_model_artifact(_M2_MODEL_PATH)

    def predict_tiles(self, batch: FieldBatch) -> list[TileResultDTO]:
        results: list[TileResultDTO] = []
        for tile_ts in batch.tiles:
            try:
                results.append(self._predict_one(tile_ts, batch.field_id))
            except Exception as exc:
                logger.exception("M2: prediction failed for tile %s: %s", tile_ts.tile_id, exc)
                results.append(self._fallback(tile_ts.tile_id, batch.field_id))
        return results

    def _predict_one(self, tile_ts: TileTimeseries, field_id: str) -> M2TileResultDTO:
        feat = extract_features(tile_ts)
        cfg = self.cfg

        irrigation_events = _count_irrigation_events(tile_ts)
        if self._artifact is not None:
            try:
                X = _feat_to_vector(
                    feat,
                    self._artifact["feature_cols"],
                    self._artifact.get("train_medians", {}),
                )
                irr_prob = float(self._artifact["model"].predict_proba(X)[0, 1])
                threshold = float(self._artifact.get("irrigation_threshold", 0.5))
                irrigation_signal = irr_prob >= threshold
                confidence = max(30, min(95, int(round(irr_prob * 100))))
            except Exception as exc:
                logger.warning("M2: model inference failed (%s) — using heuristic", exc)
                irrigation_signal = irrigation_events > 0
                confidence = _calibrate_confidence(irrigation_events, feat.valid_obs_count)
        else:
            irrigation_signal = irrigation_events > 0
            if not irrigation_signal and feat.vv_mean is not None and feat.vv_mean > cfg.vv_wet_threshold:
                last_precip = feat.precip_7d_last if feat.precip_7d_last is not None else 0.0
                if last_precip < cfg.precip_7d_rain_gate:
                    irrigation_signal = True
                    irrigation_events = max(irrigation_events, 1)
            confidence = _calibrate_confidence(irrigation_events, feat.valid_obs_count)

        if feat.valid_obs_count < 5:
            irrigation_status = "unknown"
        elif irrigation_signal:
            irrigation_status = "irrigated"
        else:
            irrigation_status = "rainfed"

        total_dry_days = _cumulative_dry_days(tile_ts)
        if total_dry_days > 0:
            risk_raw = _linear_m2(total_dry_days, 0, 90)
            risk_score = _clamp_m2(risk_raw)
        elif feat.precip_30d_last is not None:
            risk_raw = _linear_m2(
                cfg.precip_30d_adequate - feat.precip_30d_last,
                0.0,
                cfg.precip_30d_adequate - cfg.precip_30d_low,
            )
            risk_score = _clamp_m2(risk_raw)
        else:
            risk_score = 50

        if risk_score <= 25:
            wb_risk = "low"
        elif risk_score <= 50:
            wb_risk = "medium"
        elif risk_score <= 75:
            wb_risk = "high"
        else:
            wb_risk = "critical"

        trend_val = feat.vv_trend if feat.vv_trend is not None else feat.ndvi_trend
        if trend_val is not None and trend_val > 0.0005:
            trend = "improving"
        elif trend_val is not None and trend_val < -0.0005:
            trend = "degrading"
        else:
            trend = "stable"

        t = cfg.alert_thresholds or {"none": 20, "low": 45, "medium": 70}
        if risk_score <= t["none"]:
            alert = "none"
        elif risk_score <= t["low"]:
            alert = "low"
        elif risk_score <= t["medium"]:
            alert = "medium"
        else:
            alert = "high"

        explanations: list[str] = []
        if irrigation_events >= 2:
            explanations.append(
                f"Обнаружено {irrigation_events} события орошения (рост NDMI > {NDMI_RISE_THRESHOLD})"
            )
        elif irrigation_events == 1:
            explanations.append("Обнаружено 1 событие орошения (рост NDMI без осадков)")
        if feat.vv_mean is not None and feat.vv_mean > cfg.vv_wet_threshold and not irrigation_signal:
            explanations.append(f"SAR-сигнал влажной почвы (VV={feat.vv_mean:.1f} dB)")
        if risk_score > 60:
            explanations.append(
                f"Риск водного баланса: суммарных сухих дней={total_dry_days}"
                if total_dry_days > 0
                else "Риск водного баланса: недостаточно осадков"
            )

        return M2TileResultDTO(
            module="m2",
            field_id=field_id,
            tile_id=tile_ts.tile_id,
            irrigation_status=irrigation_status,  # type: ignore[arg-type]
            confidence=confidence,
            irrigation_events_detected=irrigation_events,
            water_balance_risk=wb_risk,  # type: ignore[arg-type]
            trend=trend,  # type: ignore[arg-type]
            alert_level=alert,  # type: ignore[arg-type]
            explanations=explanations,
            forecast=self._forecast_water_balance(
                risk_score=risk_score,
                vv_trend=feat.vv_trend,
                obs_count=feat.valid_obs_count,
                precip_30d=feat.precip_30d_last,
                precip_adequate=cfg.precip_30d_adequate,
            ),
        )

    @staticmethod
    def _forecast_water_balance(
        risk_score: int,
        vv_trend: float | None,
        obs_count: int,
        precip_30d: float | None,
        precip_adequate: float,
    ) -> ForecastDTO:
        precip_bonus = 10 if (precip_30d is not None and precip_30d >= precip_adequate) else 0
        slope = (-vv_trend * 1000) if vv_trend is not None else None
        return project_score(
            current_score=risk_score,
            slope_per_score_day=slope,
            horizon_days=14,
            obs_count=obs_count,
            precip_bonus=precip_bonus,
        )

    @staticmethod
    def _fallback(tile_id: str, field_id: str) -> M2TileResultDTO:
        return M2TileResultDTO(
            module="m2",
            field_id=field_id,
            tile_id=tile_id,
            irrigation_status="unknown",
            confidence=0,
            irrigation_events_detected=0,
            water_balance_risk="medium",
            trend="stable",
            alert_level="low",
            explanations=["Ошибка вычисления: недостаточно данных"],
        )
