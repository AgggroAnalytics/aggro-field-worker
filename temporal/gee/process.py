"""
Orchestrates GEE metrics for a field: tiles + date range → timeseries (same logic as geo-worker-service).
Uses temporal/gee/gee_metrics for batch reduceRegions and date sampling.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from temporalio import activity
from temporal.dto.dto import (
    GeoMetricsRequestDTO,
    GeoWorkerResponseDTO,
    TileData,
    TimeseriesRowDTO,
)
from temporal.gee.gee_metrics import (
    build_tile_fc,
    process_date_batch,
    _ensure_ee,
)

GEE_MAX_WORKERS = int(os.environ.get("GEE_MAX_WORKERS", "4"))


def _parse_date(s: str) -> datetime:
    """Parse 'YYYY-MM-DD'."""
    return datetime.strptime(s.strip()[:10], "%Y-%m-%d")


def _sample_dates(from_date: datetime, to_date: datetime) -> list[str]:
    """Fixed schedule: 4 dates per month (days 1, 8, 16, 24)."""
    anchor_days = (1, 8, 16, 24)
    dates: list[str] = []
    cursor = datetime(from_date.year, from_date.month, 1)
    while cursor <= to_date:
        for day in anchor_days:
            try:
                candidate = datetime(cursor.year, cursor.month, day)
            except ValueError:
                continue
            if from_date <= candidate <= to_date:
                dates.append(candidate.strftime("%Y-%m-%d"))
        if cursor.month == 12:
            cursor = datetime(cursor.year + 1, 1, 1)
        else:
            cursor = datetime(cursor.year, cursor.month + 1, 1)
    return dates


def _tile_geojson(tile: TileData) -> dict | None:
    """Geometry for GEE: tile_geom (full tile) or geometry (clipped)."""
    return tile.tile_geom or tile.geometry


def process_geo_metrics(request: GeoMetricsRequestDTO) -> GeoWorkerResponseDTO:
    """
    Runs GEE metrics for the given tiles and date range.
    Returns field_id and list of timeseries rows (tile_id, date, ndvi, ...).
    """
    tiles_response = request.tiles_response
    field_id = tiles_response.field_id
    from_d = _parse_date(request.from_date)
    to_d = _parse_date(request.to_date)

    if from_d > to_d:
        return GeoWorkerResponseDTO(field_id=field_id, timeseries=[])

    tiles_with_geom: list[tuple[TileData, dict]] = []
    for t in tiles_response.tiles:
        geojson = _tile_geojson(t)
        if geojson:
            tiles_with_geom.append((t, geojson))

    if not tiles_with_geom:
        return GeoWorkerResponseDTO(field_id=field_id, timeseries=[])

    tile_ids = [t.tile_id for t, _ in tiles_with_geom]
    tile_geojsons = [g for _, g in tiles_with_geom]
    n_tiles = len(tile_ids)
    dates = _sample_dates(from_d, to_d)
    total_days = (to_d - from_d).days + 1
    step = max(1, total_days // max(len(dates), 1))

    print(
        f"[geo-activity] field_id={field_id} tiles={n_tiles} dates={len(dates)} "
        f"(step {step}d of {total_days}d), workers={GEE_MAX_WORKERS}",
        file=sys.stderr,
        flush=True,
    )
    # Keep Temporal informed this activity is alive; enables fast retry if pod dies.
    activity.heartbeat({"stage": "starting", "dates_total": len(dates), "dates_done": 0})

    _ensure_ee()
    tile_fc = build_tile_fc(tile_geojsons)
    field_geom = tile_fc.geometry()
    field_centroid = field_geom.centroid(1)

    timeseries: list[TimeseriesRowDTO] = []
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=GEE_MAX_WORKERS) as pool:
            futures = {
                pool.submit(
                    process_date_batch,
                    tile_fc,
                    n_tiles,
                    field_geom,
                    field_centroid,
                    date_str,
                ): date_str
                for date_str in dates
            }
            for future in as_completed(futures):
                date_str = futures[future]
                rows = future.result()
                for i, raw in enumerate(rows):
                    if i >= n_tiles:
                        continue
                    dry = raw.get("dry_days")
                    if dry is not None and isinstance(dry, float):
                        dry = round(dry)
                    row = TimeseriesRowDTO(
                        tile_id=tile_ids[i],
                        date=date_str,
                        ndvi=raw.get("ndvi"),
                        ndmi=raw.get("ndmi"),
                        ndre=raw.get("ndre"),
                        gndvi=raw.get("gndvi"),
                        msavi=raw.get("msavi"),
                        nbr2=raw.get("nbr2"),
                        bare_soil_index=raw.get("bare_soil_index"),
                        valid_pixel_ratio=raw.get("valid_pixel_ratio"),
                        vv=raw.get("vv"),
                        vh=raw.get("vh"),
                        precipitation_mm_7d=raw.get("precipitation_mm_7d"),
                        precipitation_mm_3d=raw.get("precipitation_mm_3d"),
                        precipitation_mm_30d=raw.get("precipitation_mm_30d"),
                        temperature_c_mean=raw.get("temperature_c_mean"),
                        dry_days=dry,
                    )
                    timeseries.append(row)
                done += 1
                activity.heartbeat({"stage": "running", "dates_total": len(dates), "dates_done": done})
                print(
                    f"[geo-activity] progress {done}/{len(dates)} dates",
                    file=sys.stderr,
                    flush=True,
                )
    except Exception as e:
        if "EEException" in type(e).__name__ or "ee" in str(type(e).__module__).lower():
            raise RuntimeError(f"GEE error: {e}") from e
        raise

    timeseries.sort(key=lambda r: (str(r.tile_id), r.date))
    print(
        f"[geo-activity] field_id={field_id} done, timeseries rows={len(timeseries)}",
        file=sys.stderr,
        flush=True,
    )
    return GeoWorkerResponseDTO(field_id=field_id, timeseries=timeseries)
