"""
M0 heuristic scoring (from ml_from_ml_guy).
"""
from __future__ import annotations

from dataclasses import dataclass

from temporal.ml.embedded.contracts import TileFeatureRow
from temporal.ml.embedded.m0_config import M0Config


@dataclass
class DegradationScores:
    ndvi_score: int
    bsi_score: int
    trend_score: int
    drought_score: int
    degradation_score: int
    explanations: list[str]
    low_confidence: bool


def _linear_scale(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    scaled = (value - low) / (high - low) * 100.0
    return max(0.0, min(100.0, scaled))


def _score_ndvi(feat: TileFeatureRow, cfg: M0Config) -> tuple[int, list[str]]:
    explanations: list[str] = []

    if feat.ndvi_mean is None and feat.ndvi_p10 is None:
        return 50, []

    mean_score: float = 50.0
    p10_score: float = 50.0

    if feat.ndvi_mean is not None:
        mean_score = _linear_scale(
            cfg.ndvi_healthy_threshold - feat.ndvi_mean,
            0.0,
            cfg.ndvi_healthy_threshold - cfg.ndvi_bare_threshold,
        )

    if feat.ndvi_p10 is not None:
        p10_score = _linear_scale(
            cfg.ndvi_healthy_threshold - feat.ndvi_p10,
            0.0,
            cfg.ndvi_healthy_threshold - cfg.ndvi_bare_threshold,
        )

    w = cfg.ndvi_p10_weight
    score = int(round(w * p10_score + (1 - w) * mean_score))
    score = max(0, min(100, score))

    if score >= cfg.explanation_trigger:
        ndvi_ref = feat.ndvi_p10 if feat.ndvi_p10 is not None else feat.ndvi_mean
        explanations.append(
            f"Низкий NDVI (p10={feat.ndvi_p10:.2f}, mean={feat.ndvi_mean:.2f}): "
            f"растительный покров ниже нормы для пастбищ Казахстана (порог {cfg.ndvi_healthy_threshold})"
            if feat.ndvi_p10 is not None and feat.ndvi_mean is not None
            else f"Низкий NDVI ({ndvi_ref:.2f}): признак деградации покрова"
        )

    return score, explanations


def _score_bsi(feat: TileFeatureRow, cfg: M0Config) -> tuple[int, list[str]]:
    explanations: list[str] = []

    if feat.bsi_mean is None:
        return 50, []

    bsi_ref = feat.bsi_mean
    if feat.bsi_max is not None:
        bsi_ref = 0.7 * feat.bsi_mean + 0.3 * feat.bsi_max

    score = int(round(_linear_scale(bsi_ref, cfg.bsi_low_threshold, cfg.bsi_high_threshold)))
    score = max(0, min(100, score))

    if score >= cfg.explanation_trigger:
        explanations.append(
            f"Высокий индекс голого грунта (BSI={feat.bsi_mean:.2f}): "
            f"значительная площадь лишена растительного покрова"
        )

    return score, explanations


def _score_trend(feat: TileFeatureRow, cfg: M0Config) -> tuple[int, list[str]]:
    explanations: list[str] = []

    if feat.ndvi_trend is None:
        return 50, []

    score = int(
        round(
            _linear_scale(
                cfg.trend_score_zero_slope - feat.ndvi_trend,
                0.0,
                cfg.trend_score_zero_slope - cfg.trend_score_max_slope,
            )
        )
    )
    score = max(0, min(100, score))

    if score >= cfg.explanation_trigger:
        days = feat.obs_span_days or 0
        explanations.append(
            f"Отрицательный тренд NDVI ({feat.ndvi_trend:.5f}/день за {days} дней): "
            f"растительный покров деградирует"
        )

    return score, explanations


def _score_drought(feat: TileFeatureRow, cfg: M0Config) -> tuple[int, list[str]]:
    explanations: list[str] = []
    sub_scores: list[float] = []

    if feat.dry_days_last is not None:
        dd = feat.dry_days_last
        sub_scores.append(_linear_scale(dd, cfg.dry_days_low, cfg.dry_days_high))

    if feat.precip_30d_last is not None:
        p30 = feat.precip_30d_last
        sub_scores.append(
            _linear_scale(
                cfg.precip_30d_adequate - p30,
                0.0,
                cfg.precip_30d_adequate - cfg.precip_30d_dry,
            )
        )

    if feat.ndmi_mean is not None:
        sub_scores.append(
            _linear_scale(
                cfg.ndmi_moist - feat.ndmi_mean,
                0.0,
                cfg.ndmi_moist - cfg.ndmi_dry,
            )
        )

    if not sub_scores:
        return 50, []

    score = int(round(sum(sub_scores) / len(sub_scores)))
    score = max(0, min(100, score))

    if score >= cfg.explanation_trigger:
        parts: list[str] = []
        if feat.dry_days_last is not None:
            parts.append(f"сухих дней за 7 дней: {feat.dry_days_last}")
        if feat.precip_30d_last is not None:
            parts.append(f"осадки за 30 дней: {feat.precip_30d_last:.1f} мм")
        if feat.ndmi_mean is not None:
            parts.append(f"NDMI: {feat.ndmi_mean:.2f}")
        explanations.append(f"Водный стресс ({', '.join(parts)}): дефицит влаги на пастбище")

    return score, explanations


def _assign_class(score: int, cfg: M0Config) -> str:
    thresholds = cfg.class_thresholds
    if score <= thresholds["none"]:
        return "none"
    if score <= thresholds["mild"]:
        return "mild"
    if score <= thresholds["moderate"]:
        return "moderate"
    return "severe"


def _assign_alert(score: int, cfg: M0Config) -> str:
    thresholds = cfg.alert_thresholds
    if score <= thresholds["none"]:
        return "none"
    if score <= thresholds["low"]:
        return "low"
    if score <= thresholds["medium"]:
        return "medium"
    return "high"


def _assign_trend(feat: TileFeatureRow, cfg: M0Config) -> str:
    if feat.ndvi_trend is None:
        return "stable"
    if feat.ndvi_trend > cfg.trend_improving_threshold:
        return "improving"
    if feat.ndvi_trend < cfg.trend_degrading_threshold:
        return "degrading"
    return "stable"


def score_degradation(feat: TileFeatureRow, cfg: M0Config) -> DegradationScores:
    low_confidence = (
        feat.valid_obs_count < cfg.min_valid_obs
        or (feat.valid_pixel_ratio_mean is not None and feat.valid_pixel_ratio_mean < cfg.min_vpr)
    )

    ndvi_score, ndvi_expl = _score_ndvi(feat, cfg)
    bsi_score, bsi_expl = _score_bsi(feat, cfg)
    trend_score, trend_expl = _score_trend(feat, cfg)
    drought_score, drought_expl = _score_drought(feat, cfg)

    degradation_score = int(
        round(
            cfg.weight_ndvi * ndvi_score
            + cfg.weight_bsi * bsi_score
            + cfg.weight_trend * trend_score
            + cfg.weight_drought * drought_score
        )
    )
    degradation_score = max(0, min(100, degradation_score))

    explanations = ndvi_expl + bsi_expl + trend_expl + drought_expl
    if low_confidence:
        explanations.append(
            f"Низкое качество данных (валидных наблюдений: {feat.valid_obs_count}, "
            f"мин. требуется: {cfg.min_valid_obs}): оценка ненадёжна"
        )

    return DegradationScores(
        ndvi_score=ndvi_score,
        bsi_score=bsi_score,
        trend_score=trend_score,
        drought_score=drought_score,
        degradation_score=degradation_score,
        explanations=explanations,
        low_confidence=low_confidence,
    )
