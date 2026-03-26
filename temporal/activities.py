import os
import sys
from temporalio import activity

from temporal.dto.dto import (
    BuildPmtilesUrlsInputDTO,
    BuildPmtilesUrlsOutputDTO,
    FieldRequestDTO,
    GeoMetricsRequestDTO,
    GeoWorkerResponseDTO,
    ObservedPmtilesBuilderInputDTO,
    ObservedPmtilesBuilderOutputDTO,
    ObservedPmtilesUploaderInputDTO,
    PmtilesUrlEntry,
    PredictedPmtilesBuilderInputDTO,
    PredictedPmtilesBuilderOutputDTO,
    PredictedPmtilesUploaderInputDTO,
    TilesWorkerResponseDTO,
)
from temporal.dto.workflow_dto import MlBatchRequestDTO, MlBatchResponseDTO
from temporal.gee.process import process_geo_metrics
from temporal.ml.process import process_ml_batch
from temporal.observed_pmtiles.builder import build_observed_pmtiles
from temporal.observed_pmtiles.uploader import upload_observed_pmtiles
from temporal.predicted_pmtiles.builder import build_predicted_pmtiles
from temporal.predicted_pmtiles.uploader import upload_predicted_pmtiles
from temporal.tiles.process import process_field


@activity.defn
def cut_into_tiles(field_request: FieldRequestDTO) -> TilesWorkerResponseDTO:
    res = process_field(field_request)
    print(
        f"[tile-worker] job field_id={res.field_id} done, tiles={len(res.tiles)}",
        file=sys.stderr,
        flush=True,
    )
    return res


@activity.defn
def request_tile_gee_metrics(request: GeoMetricsRequestDTO) -> GeoWorkerResponseDTO:
    res = process_geo_metrics(request)
    print(
        f"[geo-worker] job field_id={res.field_id} done, timeseries={len(res.timeseries)}",
        file=sys.stderr,
        flush=True,
    )
    return res


@activity.defn
def run_ml_analytics_batch(request: MlBatchRequestDTO) -> MlBatchResponseDTO:
    res = process_ml_batch(request)
    print(
        f"[ml-worker] batch module={res.module} field_id={res.field_id} tiles={len(res.results)} done",
        file=sys.stderr,
        flush=True,
    )
    return res


@activity.defn
def build_observed_pmtiles_activity(
    request: ObservedPmtilesBuilderInputDTO,
) -> ObservedPmtilesBuilderOutputDTO:
    info = activity.info()
    res = build_observed_pmtiles(
        request,
        workflow_id=info.workflow_id,
        workflow_run_id=info.workflow_run_id,
    )
    return res


@activity.defn
def upload_observed_pmtiles_activity(request: ObservedPmtilesUploaderInputDTO) -> None:
    upload_observed_pmtiles(request)


@activity.defn
def build_predicted_pmtiles_activity(
    request: PredictedPmtilesBuilderInputDTO,
) -> PredictedPmtilesBuilderOutputDTO:
    info = activity.info()
    return build_predicted_pmtiles(
        request,
        workflow_id=info.workflow_id,
        workflow_run_id=info.workflow_run_id,
    )


@activity.defn
def upload_predicted_pmtiles_activity(request: PredictedPmtilesUploaderInputDTO) -> None:
    upload_predicted_pmtiles(request)


@activity.defn
def build_pmtiles_urls_activity(request: BuildPmtilesUrlsInputDTO) -> BuildPmtilesUrlsOutputDTO:
    """Build observed/predicted pmtiles URL lists. Uses request.base_url_override or env PMTILES_BASE_URL."""
    base = request.base_url_override or os.environ.get("PMTILES_BASE_URL") or ""
    base = base.rstrip("/")
    field_id_str = str(request.field_id)
    obs_bucket = "observed-pmtiles"
    pred_bucket = "predicted-pmtiles"
    observed_pmtiles_urls: list[PmtilesUrlEntry] = []
    predicted_pmtiles_urls: list[PmtilesUrlEntry] = []
    if base:
        for s in request.observed_staging_items:
            key = f"{obs_bucket}/{field_id_str}/{s.date}.pmtiles"
            observed_pmtiles_urls.append(PmtilesUrlEntry(date=s.date, url=f"{base}/{key}"))
        for s in request.predicted_staging_items:
            key = f"{pred_bucket}/{field_id_str}/{s.date}.pmtiles"
            predicted_pmtiles_urls.append(PmtilesUrlEntry(date=s.date, url=f"{base}/{key}"))
    return BuildPmtilesUrlsOutputDTO(
        observed_pmtiles_urls=observed_pmtiles_urls,
        predicted_pmtiles_urls=predicted_pmtiles_urls,
    )
