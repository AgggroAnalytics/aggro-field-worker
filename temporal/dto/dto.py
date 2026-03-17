
from typing import Any, List, Literal
from pydantic import UUID7, BaseModel, ConfigDict, field_validator
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry


class FieldRequestDTO(BaseModel):
    field_id: UUID7
    tile_size_m: int
    min_coverage_ratio: int
    include_tile_geom: bool
    field_geom: BaseGeometry
    model_config = ConfigDict(arbitrary_types_allowed=True)
    @field_validator("field_geom", mode="before")
    @classmethod
    def parse_geojson(cls, v: Any) -> BaseGeometry:
        if isinstance(v, BaseGeometry):
            return v

        try:
            geom = shape(v)
        except Exception as e:
            raise ValueError(f"Invalid GeoJSON: {e}")

        if geom.is_empty:
            raise ValueError("Geometry is empty")

        return geom


# --- Single workflow request (Go backend sends this once) ---


class FieldProcessingRequestDTO(BaseModel):
    """
    Single request for the full field processing workflow.
    Contains everything needed for: cut_into_tiles → request_tile_gee_metrics → run_ml_analytics (per tile per module).
    """

    # Tiling (cut_into_tiles)
    field_id: UUID7
    field_geom: BaseGeometry
    tile_size_m: int
    min_coverage_ratio: int
    include_tile_geom: bool

    # GEE (request_tile_gee_metrics)
    from_date: str  # YYYY-MM-DD
    to_date: str  # YYYY-MM-DD

    # ML: which modules to run per tile (default all)
    ml_modules: List[Literal["m0", "m1", "m2"]] = ["m0", "m1", "m2"]

    # Optional. If set, workflow response includes observed_pmtiles_urls and predicted_pmtiles_urls.
    pmtiles_base_url: str | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("field_geom", mode="before")
    @classmethod
    def parse_geojson(cls, v: Any) -> BaseGeometry:
        if isinstance(v, BaseGeometry):
            return v
        try:
            geom = shape(v)
        except Exception as e:
            raise ValueError(f"Invalid GeoJSON: {e}")
        if geom.is_empty:
            raise ValueError("Geometry is empty")
        return geom

    def to_field_request(self) -> "FieldRequestDTO":
        """Build request for cut_into_tiles activity."""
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


# --- Geo / GEE metrics ---


class GeoMetricsRequestDTO(BaseModel):
    """Request for GEE metrics: tiles (from tile cutter) + date range."""

    tiles_response: TilesWorkerResponseDTO
    from_date: str  # YYYY-MM-DD
    to_date: str  # YYYY-MM-DD


class TimeseriesRowDTO(BaseModel):
    """One row of timeseries: tile + date + GEE-derived metrics."""

    tile_id: UUID7
    date: str  # YYYY-MM-DD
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


class GeoWorkerResponseDTO(BaseModel):
    """Response of geo/GEE activity: field_id + timeseries list."""

    field_id: UUID7
    timeseries: List[TimeseriesRowDTO]


# --- ML analytics (m0 / m1 / m2) ---

MlModule = Literal["m0", "m1", "m2"]


class MlRequestDTO(BaseModel):
    """Request for ML analytics: one module, one tile, its timeseries."""

    module: MlModule
    field_id: UUID7
    tile_id: UUID7
    timeseries: List[TimeseriesRowDTO]


class TileTimeseriesInputDTO(BaseModel):
    """One tile and its timeseries for batch ML input."""

    tile_id: UUID7
    timeseries: List[TimeseriesRowDTO]


class MlBatchRequestDTO(BaseModel):
    """Request for ML analytics: one module, all tiles with their timeseries."""

    module: MlModule
    field_id: UUID7
    tile_timeseries: List[TileTimeseriesInputDTO]


class MlBatchResponseDTO(BaseModel):
    """Response of batch ML activity: one result per tile for the given module."""

    module: MlModule | str
    field_id: UUID7
    results: List[MlWorkerResponseDTO]


class StressScoresDTO(BaseModel):
    """M1 stress sub-scores."""

    water_stress: int
    vegetation_activity_drop: int
    heterogeneity_growth: int


class MlWorkerResponseDTO(BaseModel):
    """Response of ML activity. Fields depend on module (m0/m1/m2)."""

    module: MlModule | str
    field_id: UUID7
    tile_id: UUID7
    # m0: pasture degradation
    degradation_score: int | None = None
    degradation_level: str | None = None
    vegetation_cover_loss_score: int | None = None
    bare_soil_expansion_score: int | None = None
    heterogeneity_score: int | None = None
    # m1: health & stress
    health_score: int | None = None
    stress_score_total: int | None = None
    stress_scores: StressScoresDTO | None = None
    # m2: irrigation
    is_irrigated: bool | None = None
    confidence: float | None = None
    water_balance_status: str | None = None
    under_irrigation_risk_score: int | None = None
    over_irrigation_risk_score: int | None = None
    uniformity_score: int | None = None
    # common
    trend: str | None = None
    alert_level: str | None = None
    explanations: List[str] = []
    error: str | None = None


# --- Observed PMTiles (per-date bundles → MinIO) ---


class ObservedPmtilesStagingItemDTO(BaseModel):
    """One per-date bundle staged in MinIO (builder output → uploader input)."""

    date: str  # YYYY-MM-DD
    staging_key: str


class ObservedPmtilesBuilderInputDTO(BaseModel):
    """Input for build_observed_pmtiles: tiles + timeseries from geo."""

    field_id: UUID7
    tiles: List[TileData]
    timeseries: List[TimeseriesRowDTO]


class ObservedPmtilesBuilderOutputDTO(BaseModel):
    """Output of builder: staging keys per date (uploader consumes this)."""

    field_id: UUID7
    staging_items: List[ObservedPmtilesStagingItemDTO]


class ObservedPmtilesUploaderInputDTO(BaseModel):
    """Input for upload_observed_pmtiles: idempotent copy staging → final keys."""

    field_id: UUID7
    staging_items: List[ObservedPmtilesStagingItemDTO]


# --- Predicted PMTiles (per-date bundles with ML metrics → MinIO) ---


class PredictedPmtilesStagingItemDTO(BaseModel):
    """One per-date bundle staged in MinIO (builder output → uploader input)."""

    date: str  # YYYY-MM-DD
    staging_key: str


class PredictedPmtilesBuilderInputDTO(BaseModel):
    """Input for build_predicted_pmtiles: tiles + ml_results + dates (run after ML)."""

    field_id: UUID7
    tiles: List[TileData]
    ml_results: List[MlWorkerResponseDTO]
    dates: List[str]  # YYYY-MM-DD, same dates as observed bundles


class PredictedPmtilesBuilderOutputDTO(BaseModel):
    """Output of builder: staging keys per date (uploader consumes this)."""

    field_id: UUID7
    staging_items: List[PredictedPmtilesStagingItemDTO]


class PredictedPmtilesUploaderInputDTO(BaseModel):
    """Input for upload_predicted_pmtiles: idempotent copy staging → final keys."""

    field_id: UUID7
    staging_items: List[PredictedPmtilesStagingItemDTO]


class BuildPmtilesUrlsInputDTO(BaseModel):
    """Input for build_pmtiles_urls_activity: build URL lists from staging items and base URL (env or override)."""

    field_id: UUID7
    observed_staging_items: List[ObservedPmtilesStagingItemDTO]
    predicted_staging_items: List[PredictedPmtilesStagingItemDTO]
    base_url_override: str | None = None


class PmtilesUrlEntry(BaseModel):
    date: str
    url: str


class BuildPmtilesUrlsOutputDTO(BaseModel):
    observed_pmtiles_urls: List[PmtilesUrlEntry]
    predicted_pmtiles_urls: List[PmtilesUrlEntry]


# --- Single workflow response (returned to Go backend) ---


class FieldProcessingResponseDTO(BaseModel):
    """Result of the full field processing workflow."""

    field_id: UUID7
    tiles: List[TileData]
    timeseries: List[TimeseriesRowDTO]
    ml_results: List[MlWorkerResponseDTO]  # one per tile per requested module
    observed_pmtiles_urls: List[PmtilesUrlEntry] = []
    predicted_pmtiles_urls: List[PmtilesUrlEntry] = []

