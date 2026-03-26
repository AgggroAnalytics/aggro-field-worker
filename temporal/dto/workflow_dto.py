"""
Sandbox-safe DTOs for workflow code. No shapely/numpy — workflow runs in Temporal sandbox.
Activities use temporal.dto.dto (with shapely); payloads serialize to the same JSON shape.
"""
from typing import Any, List, Literal

from pydantic import UUID7, BaseModel, ConfigDict

MlModule = Literal["m0", "m1", "m2"]


class FieldRequestDTO(BaseModel):
    field_id: UUID7
    tile_size_m: int
    min_coverage_ratio: int
    include_tile_geom: bool
    field_geom: Any  # GeoJSON dict; no shapely in sandbox

    model_config = ConfigDict(arbitrary_types_allowed=True)


class FieldProcessingRequestDTO(BaseModel):
    field_id: UUID7
    field_geom: Any  # GeoJSON dict
    tile_size_m: int
    min_coverage_ratio: int
    include_tile_geom: bool
    from_date: str
    to_date: str
    ml_modules: List[MlModule] = ["m0", "m1", "m2"]
    pmtiles_base_url: str | None = None  # if set, response includes pmtiles URL lists
    backend_finalize_task_queue: str = (
        "aggro-backend"  # Temporal queue for Go finalize_field_processing_db activity
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def to_field_request(self) -> FieldRequestDTO:
        return FieldRequestDTO(
            field_id=self.field_id,
            tile_size_m=self.tile_size_m,
            min_coverage_ratio=self.min_coverage_ratio,
            include_tile_geom=self.include_tile_geom,
            field_geom=self.field_geom,
        )


class TileData(BaseModel):
    tile_id: UUID7
    grid_x: float
    grid_y: float
    coverage_ratio: float
    is_clipped: bool
    tile_size_m: float
    geometry: dict[str, Any]
    tile_geom: dict[str, Any] | None


class TilesWorkerResponseDTO(BaseModel):
    field_id: UUID7
    tiles: List[TileData]


class TimeseriesRowDTO(BaseModel):
    tile_id: UUID7
    date: str
    ndvi: float | None = None
    ndmi: float | None = None
    ndre: float | None = None
    gndvi: float | None = None
    msavi: float | None = None
    nbr2: float | None = None
    bare_soil_index: float | None = None
    valid_pixel_ratio: float | None = None
    vv: float | None = None
    vh: float | None = None
    precipitation_mm_7d: float | None = None
    precipitation_mm_3d: float | None = None
    precipitation_mm_30d: float | None = None
    temperature_c_mean: float | None = None
    dry_days: int | None = None


class GeoMetricsRequestDTO(BaseModel):
    tiles_response: TilesWorkerResponseDTO
    from_date: str
    to_date: str


class GeoWorkerResponseDTO(BaseModel):
    field_id: UUID7
    timeseries: List[TimeseriesRowDTO]


class StressScoresDTO(BaseModel):
    water_stress: int
    vegetation_activity_drop: int
    heterogeneity_growth: int


class ForecastDTO(BaseModel):
    horizon_days: int
    projected_score: int
    confidence: int
    direction: Literal["improving", "stable", "degrading"]


class MlWorkerResponseDTO(BaseModel):
    module: MlModule | str
    field_id: UUID7
    tile_id: UUID7
    degradation_score: int | None = None
    degradation_class: str | None = None
    health_score: int | None = None
    stress_score_total: int | None = None
    stress_scores: StressScoresDTO | None = None
    confidence: float | None = None
    irrigation_status: str | None = None
    irrigation_events_detected: int | None = None
    water_balance_risk: str | None = None
    trend: str | None = None
    alert_level: str | None = None
    forecast: ForecastDTO | None = None
    explanations: List[str] = []
    error: str | None = None


class TileTimeseriesInputDTO(BaseModel):
    tile_id: UUID7
    timeseries: List[TimeseriesRowDTO]


class MlRequestDTO(BaseModel):
    """One module, one tile, timeseries (embedded batch uses this per tile)."""

    module: MlModule
    field_id: UUID7
    tile_id: UUID7
    timeseries: List[TimeseriesRowDTO]


class MlBatchRequestDTO(BaseModel):
    module: MlModule
    field_id: UUID7
    tile_timeseries: List[TileTimeseriesInputDTO]


class MlBatchResponseDTO(BaseModel):
    """Batch ML activity return type — must live in this module so Temporal workflow decoding sees a fully built model."""

    module: MlModule | str
    field_id: UUID7
    results: List[MlWorkerResponseDTO]


class ObservedPmtilesStagingItemDTO(BaseModel):
    date: str
    staging_key: str


class ObservedPmtilesBuilderInputDTO(BaseModel):
    field_id: UUID7
    tiles: List[TileData]
    timeseries: List[TimeseriesRowDTO]


class ObservedPmtilesBuilderOutputDTO(BaseModel):
    field_id: UUID7
    staging_items: List[ObservedPmtilesStagingItemDTO]


class ObservedPmtilesUploaderInputDTO(BaseModel):
    field_id: UUID7
    staging_items: List[ObservedPmtilesStagingItemDTO]


class PredictedPmtilesStagingItemDTO(BaseModel):
    date: str
    staging_key: str


class PredictedPmtilesBuilderInputDTO(BaseModel):
    field_id: UUID7
    tiles: List[TileData]
    ml_results: List[MlWorkerResponseDTO]
    reference_date: str


class PredictedPmtilesBuilderOutputDTO(BaseModel):
    field_id: UUID7
    staging_items: List[PredictedPmtilesStagingItemDTO]


class PredictedPmtilesUploaderInputDTO(BaseModel):
    field_id: UUID7
    staging_items: List[PredictedPmtilesStagingItemDTO]


class BuildPmtilesUrlsInputDTO(BaseModel):
    field_id: UUID7
    observed_staging_items: List[ObservedPmtilesStagingItemDTO]
    predicted_staging_items: List[PredictedPmtilesStagingItemDTO]
    base_url_override: str | None = None


class BuildPmtilesUrlsOutputDTO(BaseModel):
    observed_pmtiles_urls: List["PmtilesUrlEntry"]
    predicted_pmtiles_urls: List["PmtilesUrlEntry"]


class PmtilesUrlEntry(BaseModel):
    date: str
    url: str


class FieldProcessingResponseDTO(BaseModel):
    field_id: UUID7
    tiles: List[TileData]
    timeseries: List[TimeseriesRowDTO]
    ml_results: List[MlWorkerResponseDTO]
    observed_pmtiles_urls: List[PmtilesUrlEntry] = []
    predicted_pmtiles_urls: List[PmtilesUrlEntry] = []
