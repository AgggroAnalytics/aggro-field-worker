import math
import uuid
from pyproj import Transformer
from shapely import box, make_valid
from shapely.geometry import mapping
from shapely.ops import transform

from temporal.dto.dto import FieldRequestDTO, TileData, TilesWorkerResponseDTO
from temporal.tiles.helpers import extract_polygonal, get_utm_crs, normalize_polygonal


def process_field(field_request: FieldRequestDTO) -> TilesWorkerResponseDTO:
    geom_wgs64 = normalize_polygonal(extract_polygonal(field_request.field_geom))
    centroid = geom_wgs64.centroid
    utm_crs = get_utm_crs(centroid.x, centroid.y)
    to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True).transform
    to_wgs84 = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True).transform
    geom_utm = transform(to_utm, geom_wgs64)
    if not geom_utm.is_valid:
        geom_utm = make_valid(geom_utm)
        geom_utm = extract_polygonal(geom_utm) or geom_utm
    if geom_utm is None or geom_utm.is_empty:
        raise ValueError("Field geometry is invalid and could not be repaired")

    tile_size_m = float(field_request.tile_size_m)
    min_coverage_ratio = float(field_request.min_coverage_ratio) / 100.0  # 0-100 -> 0-1
    include_tile_geom = bool(field_request.include_tile_geom)
    minx, miny, maxx, maxy = geom_utm.bounds

    start_x = math.floor(minx / tile_size_m) * tile_size_m
    start_y = math.floor(miny / tile_size_m) * tile_size_m
    end_x = math.ceil(maxx / tile_size_m) * tile_size_m
    end_y = math.ceil(maxy / tile_size_m) * tile_size_m

    tiles: list[TileData] = []
    grid_y = 0
    y = start_y
    while y < end_y:
        grid_x = 0
        x = start_x
        while x < end_x:
            tile_geom_utm = box(x, y, x + tile_size_m, y + tile_size_m)
            if not tile_geom_utm.intersects(geom_utm):
                x += tile_size_m
                grid_x += 1
                continue
            analysis_geom_utm = tile_geom_utm.intersection(geom_utm)
            analysis_geom_utm = extract_polygonal(analysis_geom_utm)
            if analysis_geom_utm is None or analysis_geom_utm.is_empty:
                x += tile_size_m
                grid_x += 1
                continue
            coverage_ratio = float(analysis_geom_utm.area / tile_geom_utm.area)
            if coverage_ratio < min_coverage_ratio:
                x += tile_size_m
                grid_x += 1
                continue
            analysis_geom_wgs84 = transform(to_wgs84, analysis_geom_utm)
            tile_geom_wgs84 = transform(to_wgs84, tile_geom_utm)
            tile_id = uuid.uuid7()
            tile_data = TileData(
                tile_id=tile_id,
                grid_x=grid_x,
                grid_y=grid_y,
                coverage_ratio=coverage_ratio,
                is_clipped=coverage_ratio < 0.999999,
                tile_size_m=tile_size_m,
                geometry=mapping(analysis_geom_wgs84),
                tile_geom=None,
            )
            if include_tile_geom:
                tile_data.tile_geom = mapping(tile_geom_wgs84)
            tiles.append(tile_data)
            x += tile_size_m
            grid_x += 1
        y += tile_size_m
        grid_y += 1

    return TilesWorkerResponseDTO(field_id=field_request.field_id, tiles=tiles)
