"""
Temporal worker: field-processing queue — tiles, GEE, ML, PMTiles workflows/activities.
DB finalization runs on a separate process: aggro-backend cmd/temporal-worker (queue aggro-backend).
Set TEMPORAL_ADDRESS and TEMPORAL_TASK_QUEUE (default field-processing).
GEE: GEE_CREDENTIALS_ENC + SOPS_AGE_KEY_FILE or secrets/sops/age.key.
"""
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

# Resolve GEE credentials from SOPS if GEE_CREDENTIALS_ENC is set (no k8s secrets)
from gee_credentials import ensure_gee_credentials

ensure_gee_credentials()

from temporalio.worker import Worker
from temporalio.client import Client


async def main() -> None:
    address = os.environ.get("TEMPORAL_ADDRESS", "localhost:7233")
    task_queue = os.environ.get("TEMPORAL_TASK_QUEUE", "field-processing")
    namespace = os.environ.get("TEMPORAL_NAMESPACE", "default")

    client = await Client.connect(address, namespace=namespace)

    # Import after client so worker process has full app in path
    from temporal.workflows import FieldProcessingWorkflow
    from temporal.activities import (
        build_pmtiles_urls_activity,
        build_predicted_pmtiles_activity,
        build_observed_pmtiles_activity,
        cut_into_tiles,
        request_tile_gee_metrics,
        run_ml_analytics_batch,
        upload_observed_pmtiles_activity,
        upload_predicted_pmtiles_activity,
    )

    # Sync activities must run in a thread pool
    activity_executor = ThreadPoolExecutor(max_workers=4)

    worker = Worker(
        client,
        task_queue=task_queue,
        workflows=[FieldProcessingWorkflow],
        activities=[
            build_pmtiles_urls_activity,
            build_predicted_pmtiles_activity,
            build_observed_pmtiles_activity,
            cut_into_tiles,
            request_tile_gee_metrics,
            run_ml_analytics_batch,
            upload_observed_pmtiles_activity,
            upload_predicted_pmtiles_activity,
        ],
        activity_executor=activity_executor,
        # On SIGTERM (k8s preStop/rollout), time for activities to observe cancel and exit cleanly.
        # Keep below pod terminationGracePeriodSeconds (see infra/k8s/aggro-field-worker.yaml).
        graceful_shutdown_timeout=timedelta(seconds=90),
    )
    print(f"[worker] listening on {address} task_queue={task_queue}", flush=True)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
