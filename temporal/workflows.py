import asyncio
from datetime import timedelta
from temporalio import workflow

# Sandbox-safe DTOs (no shapely/numpy). Activities use dto.dto and receive same JSON.
from temporal.dto.workflow_dto import (
    BuildPmtilesUrlsInputDTO,
    FieldProcessingRequestDTO,
    FieldProcessingResponseDTO,
    GeoMetricsRequestDTO,
    MlBatchRequestDTO,
    ObservedPmtilesBuilderInputDTO,
    ObservedPmtilesUploaderInputDTO,
    PredictedPmtilesBuilderInputDTO,
    PredictedPmtilesUploaderInputDTO,
    TileTimeseriesInputDTO,
)


def _as_dict(obj):
    """Convert activity result (dto.dto) to dict so workflow_dto can validate."""
    return obj.model_dump() if hasattr(obj, "model_dump") else obj


def _item_date(item) -> str:
    """Get date from staging item (may be dict or object after activity round-trip)."""
    return item["date"] if isinstance(item, dict) else item.date


def _as_dict_exclude_none(obj) -> dict:
    """Convert to dict and drop keys with None values (cleaner ML results)."""
    d = obj.model_dump() if hasattr(obj, "model_dump") else (obj if isinstance(obj, dict) else {})
    return {k: v for k, v in d.items() if v is not None}


# Import activities (sandbox)
with workflow.unsafe.imports_passed_through():
    from activities import (
        build_pmtiles_urls_activity,
        build_predicted_pmtiles_activity,
        build_observed_pmtiles_activity,
        cut_into_tiles,
        request_tile_gee_metrics,
        run_ml_analytics_batch,
        upload_observed_pmtiles_activity,
        upload_predicted_pmtiles_activity,
    )


@workflow.defn
class FieldProcessingWorkflow:
    """Full pipeline: cut tiles → GEE timeseries → ML analytics per tile per module."""

    @workflow.run
    async def run(self, request: FieldProcessingRequestDTO) -> FieldProcessingResponseDTO:
        activity_timeout = timedelta(minutes=2)
        long_timeout = timedelta(minutes=30)

        # 1. Cut field into tiles
        tiles_response = await workflow.execute_activity(
            cut_into_tiles,
            request.to_field_request(),
            schedule_to_close_timeout=activity_timeout,
        )

        # 2. Fetch GEE metrics for all tiles over date range (activity returns dto.dto; pass dict for workflow_dto)
        geo_request = GeoMetricsRequestDTO(
            tiles_response=_as_dict(tiles_response),
            from_date=request.from_date,
            to_date=request.to_date,
        )
        geo_response = await workflow.execute_activity(
            request_tile_gee_metrics,
            geo_request,
            schedule_to_close_timeout=long_timeout,
        )

        # 3. Group timeseries by tile_id for ML
        timeseries_by_tile: dict[str, list] = {}
        for row in geo_response.timeseries:
            tid = str(row.tile_id)
            if tid not in timeseries_by_tile:
                timeseries_by_tile[tid] = []
            timeseries_by_tile[tid].append(row)

        # 4. Run ML analytics (batch per module) and observed-pmtiles in parallel (convert to dict for workflow_dto)
        tile_timeseries = [
            TileTimeseriesInputDTO(
                tile_id=tile.tile_id,
                timeseries=[_as_dict(r) for r in timeseries_by_tile.get(str(tile.tile_id), [])],
            )
            for tile in tiles_response.tiles
        ]
        ml_tasks = [
            workflow.execute_activity(
                run_ml_analytics_batch,
                MlBatchRequestDTO(
                    module=module,
                    field_id=request.field_id,
                    tile_timeseries=tile_timeseries,
                ),
                schedule_to_close_timeout=activity_timeout,
            )
            for module in request.ml_modules
        ]
        observed_builder_input = ObservedPmtilesBuilderInputDTO(
            field_id=request.field_id,
            tiles=[_as_dict(t) for t in tiles_response.tiles],
            timeseries=[_as_dict(r) for r in geo_response.timeseries],
        )

        async def run_ml_branch():
            if not ml_tasks:
                return []
            batch_responses = await asyncio.gather(*ml_tasks)
            return [r for batch in batch_responses for r in batch.results]

        async def run_observed_pmtiles_branch():
            builder_out = await workflow.execute_activity(
                build_observed_pmtiles_activity,
                observed_builder_input,
                schedule_to_close_timeout=long_timeout,
            )
            await workflow.execute_activity(
                upload_observed_pmtiles_activity,
                ObservedPmtilesUploaderInputDTO(
                    field_id=builder_out.field_id,
                    staging_items=[_as_dict(s) for s in builder_out.staging_items],
                ),
                schedule_to_close_timeout=activity_timeout,
            )
            return builder_out

        ml_results_list, observed_builder_out = await asyncio.gather(
            run_ml_branch(),
            run_observed_pmtiles_branch(),
        )

        # 5. Predicted PMTiles (after ML): same dates as observed, properties = ML metrics
        dates_for_predicted = sorted(
            {row.date for row in geo_response.timeseries},
        )
        predicted_builder_input = PredictedPmtilesBuilderInputDTO(
            field_id=request.field_id,
            tiles=[_as_dict(t) for t in tiles_response.tiles],
            ml_results=[_as_dict(r) for r in ml_results_list],
            dates=dates_for_predicted,
        )
        predicted_builder_out = await workflow.execute_activity(
            build_predicted_pmtiles_activity,
            predicted_builder_input,
            schedule_to_close_timeout=long_timeout,
        )
        # Defensive: activity may return null or empty staging_items in edge cases
        pred_staging = predicted_builder_out.staging_items if predicted_builder_out else []
        obs_staging = observed_builder_out.staging_items if observed_builder_out else []
        pred_field_id = predicted_builder_out.field_id if predicted_builder_out else request.field_id

        await workflow.execute_activity(
            upload_predicted_pmtiles_activity,
            PredictedPmtilesUploaderInputDTO(
                field_id=pred_field_id,
                staging_items=[_as_dict(s) for s in pred_staging],
            ),
            schedule_to_close_timeout=activity_timeout,
        )

        # Build pmtiles URL lists (uses PMTILES_BASE_URL env or request.pmtiles_base_url)
        urls_result = await workflow.execute_activity(
            build_pmtiles_urls_activity,
            BuildPmtilesUrlsInputDTO(
                field_id=request.field_id,
                observed_staging_items=[_as_dict(s) for s in obs_staging],
                predicted_staging_items=[_as_dict(s) for s in pred_staging],
                base_url_override=request.pmtiles_base_url,
            ),
            schedule_to_close_timeout=activity_timeout,
        )
        # Activity result may be dict after round-trip. Convert to dict so workflow_dto validates as its own PmtilesUrlEntry.
        obs_urls = urls_result.get("observed_pmtiles_urls", []) if isinstance(urls_result, dict) else urls_result.observed_pmtiles_urls
        pred_urls = urls_result.get("predicted_pmtiles_urls", []) if isinstance(urls_result, dict) else urls_result.predicted_pmtiles_urls
        obs_urls = [_as_dict(e) for e in obs_urls]
        pred_urls = [_as_dict(e) for e in pred_urls]

        response = FieldProcessingResponseDTO(
            field_id=request.field_id,
            tiles=[_as_dict(t) for t in tiles_response.tiles],
            timeseries=[_as_dict(r) for r in geo_response.timeseries],
            ml_results=[_as_dict_exclude_none(r) for r in ml_results_list],
            observed_pmtiles_urls=obs_urls,
            predicted_pmtiles_urls=pred_urls,
        )
        # Last step: persist to backend DB (activity runs on aggro-backend worker, Go repo).
        await workflow.execute_activity(
            "finalize_field_processing_db",
            response.model_dump(mode="json"),
            task_queue=request.backend_finalize_task_queue,
            schedule_to_close_timeout=timedelta(minutes=15),
        )
        return response
