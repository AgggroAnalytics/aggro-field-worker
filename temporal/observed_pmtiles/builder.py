"""
Builds per-date PMTiles bundles: tiles + GEE metrics as feature properties.
One bundle per date → GeoJSON → tippecanoe → PMTiles → upload to MinIO staging.
Requires tippecanoe on PATH (e.g. from package manager or Docker).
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
    ObservedPmtilesBuilderInputDTO,
    ObservedPmtilesBuilderOutputDTO,
    ObservedPmtilesStagingItemDTO,
    TileData,
    TimeseriesRowDTO,
)

MINIO_ENDPOINT = os.environ.get("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.environ.get("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.environ.get("MINIO_SECRET_KEY", "minioadmin")
OBSERVED_PMTILES_BUCKET = os.environ.get("OBSERVED_PMTILES_BUCKET", "observed-pmtiles")
OBSERVED_PMTILES_USE_SSL = os.environ.get("OBSERVED_PMTILES_USE_SSL", "false").lower() == "true"


def _tile_geojson(tile: TileData) -> dict:
    """Geometry for rendering should stay clipped to field boundary."""
    return tile.geometry


# Map-facing metrics only (aligned with frontend map picker); no SAR / auxiliary counts.
_OBSERVED_MAP_KEYS = frozenset(
    {
        "ndvi",
        "ndmi",
        "ndre",
        "gndvi",
        "msavi",
        "nbr2",
        "bare_soil_index",
        "valid_pixel_ratio",
        "precipitation_mm_7d",
        "precipitation_mm_3d",
        "precipitation_mm_30d",
        "temperature_c_mean",
    }
)


def _row_to_properties(row: TimeseriesRowDTO) -> dict:
    """Serializable properties for GeoJSON (omit None so frontend gets clean numbers)."""
    raw = {
        "tile_id": str(row.tile_id),
        "date": row.date,
        "ndvi": row.ndvi,
        "ndmi": row.ndmi,
        "ndre": row.ndre,
        "gndvi": row.gndvi,
        "msavi": row.msavi,
        "nbr2": row.nbr2,
        "bare_soil_index": row.bare_soil_index,
        "valid_pixel_ratio": row.valid_pixel_ratio,
        "precipitation_mm_7d": row.precipitation_mm_7d,
        "precipitation_mm_3d": row.precipitation_mm_3d,
        "precipitation_mm_30d": row.precipitation_mm_30d,
        "temperature_c_mean": row.temperature_c_mean,
    }
    raw = {k: v for k, v in raw.items() if v is not None}
    return {k: v for k, v in raw.items() if k in ("tile_id", "date") or k in _OBSERVED_MAP_KEYS}


def _normalize_tile_id(tid: str | object) -> str:
    """Ensure tile_id is a string for lookup (UUID may serialize with/without dashes)."""
    s = str(tid).strip().lower()
    if len(s) == 32 and "-" not in s:
        return f"{s[:8]}-{s[8:12]}-{s[12:16]}-{s[16:20]}-{s[20:]}"
    return s


def _build_geojson_for_date(
    tiles_by_id: dict[str, TileData],
    rows_for_date: list[TimeseriesRowDTO],
) -> dict:
    """Build GeoJSON FeatureCollection for one date; one feature per tile, properties = GEE metrics."""
    features: list[dict] = []
    for row in rows_for_date:
        tid = _normalize_tile_id(row.tile_id)
        tile = tiles_by_id.get(tid) or tiles_by_id.get(str(row.tile_id).strip())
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
            "properties": _row_to_properties(row),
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
    return f"observed-pmtiles/staging/{workflow_id}/{workflow_run_id}"


def build_observed_pmtiles(
    request: ObservedPmtilesBuilderInputDTO,
    workflow_id: str,
    workflow_run_id: str,
) -> ObservedPmtilesBuilderOutputDTO:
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
    by_date: dict[str, list[TimeseriesRowDTO]] = defaultdict(list)
    for row in request.timeseries:
        by_date[row.date].append(row)

    n_tiles = len(tiles_by_id)
    n_ts = sum(len(rows) for rows in by_date.values())
    print(
        f"[observed-pmtiles] field_id={request.field_id} tiles={n_tiles} timeseries_rows={n_ts} dates={len(by_date)}",
        file=sys.stderr,
        flush=True,
    )
    if not by_date:
        print("[observed-pmtiles] no dates in timeseries", file=sys.stderr, flush=True)
        return ObservedPmtilesBuilderOutputDTO(
            field_id=request.field_id,
            staging_items=[],
        )

    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=OBSERVED_PMTILES_USE_SSL,
    )
    bucket = OBSERVED_PMTILES_BUCKET
    try:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
    except Exception as e:
        print(f"[observed-pmtiles] bucket check/create failed: {e}", file=sys.stderr, flush=True)
        raise

    staging_prefix = _get_staging_prefix(workflow_id, workflow_run_id)
    staging_items: list[ObservedPmtilesStagingItemDTO] = []

    for date in sorted(by_date.keys()):
        rows = by_date[date]
        fc = _build_geojson_for_date(tiles_by_id, rows)
        if not fc["features"]:
            print(
                f"[observed-pmtiles] skip date {date}: no features (rows={len(rows)}, tiles={len(tiles_by_id)})",
                file=sys.stderr,
                flush=True,
            )
            continue
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".geojson",
            delete=False,
            prefix="observed_",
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
            staging_items.append(ObservedPmtilesStagingItemDTO(date=date, staging_key=staging_key))
            print(
                f"[observed-pmtiles] date={date} rows={len(rows)} → pmtiles",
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
        f"[observed-pmtiles] built {len(staging_items)} bundles for field_id={request.field_id}",
        file=sys.stderr,
        flush=True,
    )
    return ObservedPmtilesBuilderOutputDTO(
        field_id=request.field_id,
        staging_items=staging_items,
    )
