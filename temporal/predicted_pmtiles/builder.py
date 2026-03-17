"""
Builds per-date PMTiles bundles: same tiles as observed, but properties = ML predicted metrics.
One bundle per date → GeoJSON → tippecanoe → PMTiles → upload to MinIO staging.
Requires tippecanoe on PATH.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

from shapely.geometry import shape
from minio import Minio

from temporal.dto.dto import (
    MlWorkerResponseDTO,
    PredictedPmtilesBuilderInputDTO,
    PredictedPmtilesBuilderOutputDTO,
    PredictedPmtilesStagingItemDTO,
    TileData,
)

MINIO_ENDPOINT = os.environ.get("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.environ.get("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.environ.get("MINIO_SECRET_KEY", "minioadmin")
PREDICTED_PMTILES_BUCKET = os.environ.get("PREDICTED_PMTILES_BUCKET", "predicted-pmtiles")
PREDICTED_PMTILES_USE_SSL = os.environ.get("PREDICTED_PMTILES_USE_SSL", "false").lower() == "true"


def _normalize_tile_id(tid: str | object) -> str:
    """Ensure tile_id is a string for lookup (UUID may serialize with/without dashes)."""
    s = str(tid).strip().lower()
    if len(s) == 32 and "-" not in s:
        return f"{s[:8]}-{s[8:12]}-{s[12:16]}-{s[16:20]}-{s[20:]}"
    return s


def _tile_geojson(tile: TileData) -> dict:
    """Geometry for the tile (tile_geom or geometry)."""
    return tile.tile_geom if tile.tile_geom is not None else tile.geometry


def _ml_result_to_properties(r: MlWorkerResponseDTO, date: str) -> dict:
    """Flatten one ML result to GeoJSON-friendly properties (omit None)."""
    out: dict = {
        "tile_id": str(r.tile_id),
        "date": date,
        "module": r.module,
        "degradation_score": r.degradation_score,
        "degradation_level": r.degradation_level,
        "vegetation_cover_loss_score": r.vegetation_cover_loss_score,
        "bare_soil_expansion_score": r.bare_soil_expansion_score,
        "heterogeneity_score": r.heterogeneity_score,
        "health_score": r.health_score,
        "stress_score_total": r.stress_score_total,
        "is_irrigated": r.is_irrigated,
        "confidence": r.confidence,
        "water_balance_status": r.water_balance_status,
        "under_irrigation_risk_score": r.under_irrigation_risk_score,
        "over_irrigation_risk_score": r.over_irrigation_risk_score,
        "uniformity_score": r.uniformity_score,
        "trend": r.trend,
        "alert_level": r.alert_level,
        "error": r.error,
    }
    if r.stress_scores is not None:
        out["water_stress"] = r.stress_scores.water_stress
        out["vegetation_activity_drop"] = r.stress_scores.vegetation_activity_drop
        out["heterogeneity_growth"] = r.stress_scores.heterogeneity_growth
    return {k: v for k, v in out.items() if v is not None}


def _merge_ml_properties_by_tile(
    ml_results: list[MlWorkerResponseDTO],
    date: str,
) -> dict[str, dict]:
    """Group ML results by tile_id and merge into one properties dict per tile."""
    by_tile: dict[str, list[dict]] = defaultdict(list)
    for r in ml_results:
        tid = str(r.tile_id)
        by_tile[tid].append(_ml_result_to_properties(r, date))
    merged: dict[str, dict] = {}
    for tid, props_list in by_tile.items():
        combined: dict = {"tile_id": tid, "date": date}
        for p in props_list:
            for k, v in p.items():
                if k in ("tile_id", "date"):
                    continue
                combined[k] = v
        merged[tid] = {k: v for k, v in combined.items() if v is not None}
    return merged


def _build_geojson_for_date(
    tiles_by_id: dict[str, TileData],
    tile_properties: dict[str, dict],
) -> dict:
    """Build GeoJSON FeatureCollection for one date; one feature per tile, properties = ML metrics."""
    features: list[dict] = []
    for tid_raw, props in tile_properties.items():
        tid = _normalize_tile_id(tid_raw)
        tile = tiles_by_id.get(tid) or tiles_by_id.get(str(tid_raw).strip())
        if tile is None:
            continue
        try:
            geom = shape(_tile_geojson(tile))
        except Exception:
            continue
        if geom.is_empty:
            continue
        features.append({
            "type": "Feature",
            "geometry": geom.__geo_interface__,
            "properties": props,
        })
    return {"type": "FeatureCollection", "features": features}


def _run_tippecanoe(geojson_path: str, pmtiles_path: str) -> None:
    """Run tippecanoe to produce PMTiles. Raises on failure."""
    cmd = [
        "tippecanoe",
        "-o", pmtiles_path,
        "-z", "14",
        "-Z", "0",
        "--no-tile-compression",
        "--force",
        "-L", "tiles:" + geojson_path,
        geojson_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"tippecanoe failed: {result.stderr or result.stdout or result.returncode}")


def _get_staging_prefix(workflow_id: str, workflow_run_id: str) -> str:
    return f"predicted-pmtiles/staging/{workflow_id}/{workflow_run_id}"


def build_predicted_pmtiles(
    request: PredictedPmtilesBuilderInputDTO,
    workflow_id: str,
    workflow_run_id: str,
) -> PredictedPmtilesBuilderOutputDTO:
    """
    For each date: build GeoJSON → tippecanoe → PMTiles, upload to MinIO staging.
    Returns staging keys for the uploader. Requires tippecanoe on PATH.
    """
    tiles_by_id: dict[str, TileData] = {}
    for t in request.tiles:
        k = _normalize_tile_id(t.tile_id)
        tiles_by_id[k] = t
        if str(t.tile_id) != k:
            tiles_by_id[str(t.tile_id).strip()] = t
    print(
        f"[predicted-pmtiles] field_id={request.field_id} tiles={len(tiles_by_id)} ml_results={len(request.ml_results)} dates={len(request.dates)}",
        file=sys.stderr,
        flush=True,
    )
    if not request.dates:
        print("[predicted-pmtiles] no dates", file=sys.stderr, flush=True)
        return PredictedPmtilesBuilderOutputDTO(
            field_id=request.field_id,
            staging_items=[],
        )

    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=PREDICTED_PMTILES_USE_SSL,
    )
    bucket = PREDICTED_PMTILES_BUCKET
    try:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
    except Exception as e:
        print(f"[predicted-pmtiles] bucket check/create failed: {e}", file=sys.stderr, flush=True)
        raise

    staging_prefix = _get_staging_prefix(workflow_id, workflow_run_id)
    staging_items: list[PredictedPmtilesStagingItemDTO] = []

    for date in sorted(request.dates):
        tile_props = _merge_ml_properties_by_tile(request.ml_results, date)
        fc = _build_geojson_for_date(tiles_by_id, tile_props)
        if not fc["features"]:
            print(
                f"[predicted-pmtiles] skip date {date}: no features (tile_props={len(tile_props)}, tiles={len(tiles_by_id)})",
                file=sys.stderr,
                flush=True,
            )
            continue
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".geojson",
            delete=False,
            prefix="predicted_",
        ) as f_geojson:
            json.dump(fc, f_geojson, default=str)
            geojson_path = f_geojson.name
        pmtiles_path = geojson_path.replace(".geojson", ".pmtiles")
        try:
            _run_tippecanoe(geojson_path, pmtiles_path)
            with open(pmtiles_path, "rb") as f:
                pmtiles_bytes = f.read()
            buf = io.BytesIO(pmtiles_bytes)
            staging_key = f"{staging_prefix}/{date}.pmtiles"
            client.put_object(
                bucket,
                staging_key,
                buf,
                length=len(pmtiles_bytes),
                content_type="application/octet-stream",
            )
            staging_items.append(PredictedPmtilesStagingItemDTO(date=date, staging_key=staging_key))
            print(
                f"[predicted-pmtiles] date={date} tile_props={len(tile_props)} → pmtiles",
                file=sys.stderr,
                flush=True,
            )
        finally:
            try:
                os.unlink(geojson_path)
            except OSError:
                pass
            try:
                os.unlink(pmtiles_path)
            except OSError:
                pass

    print(
        f"[predicted-pmtiles] built {len(staging_items)} bundles for field_id={request.field_id}",
        file=sys.stderr,
        flush=True,
    )
    return PredictedPmtilesBuilderOutputDTO(
        field_id=request.field_id,
        staging_items=staging_items,
    )
