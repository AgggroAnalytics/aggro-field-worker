"""
Idempotent upload: copy staging objects to deterministic final keys, then remove staging.
Final key: observed-pmtiles/{field_id}/{date}.pmtiles
"""
from __future__ import annotations

import os
import sys

from minio import Minio
from minio.commonconfig import CopySource

from temporal.dto.dto import (
    ObservedPmtilesStagingItemDTO,
    ObservedPmtilesUploaderInputDTO,
)

MINIO_ENDPOINT = os.environ.get("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.environ.get("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.environ.get("MINIO_SECRET_KEY", "minioadmin")
OBSERVED_PMTILES_BUCKET = os.environ.get("OBSERVED_PMTILES_BUCKET", "observed-pmtiles")
OBSERVED_PMTILES_USE_SSL = os.environ.get("OBSERVED_PMTILES_USE_SSL", "false").lower() == "true"


def _final_key(field_id: str, date: str) -> str:
    """Deterministic object key for idempotent uploads."""
    return f"observed-pmtiles/{field_id}/{date}.pmtiles"


def upload_observed_pmtiles(request: ObservedPmtilesUploaderInputDTO) -> None:
    """
    For each staging item: copy to final key (overwrite), then remove staging object.
    Same field_id + date always produce the same key → idempotent.
    """
    if not request.staging_items:
        print("[observed-pmtiles] uploader: no staging items", file=sys.stderr, flush=True)
        return

    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=OBSERVED_PMTILES_USE_SSL,
    )
    bucket = OBSERVED_PMTILES_BUCKET
    field_id_str = str(request.field_id)

    for item in request.staging_items:
        final = _final_key(field_id_str, item.date)
        try:
            client.copy_object(
                bucket,
                final,
                CopySource(bucket, item.staging_key),
            )
            client.remove_object(bucket, item.staging_key)
        except Exception as e:
            print(
                f"[observed-pmtiles] upload failed {item.staging_key} -> {final}: {e}",
                file=sys.stderr,
                flush=True,
            )
            raise

    print(
        f"[observed-pmtiles] uploaded {len(request.staging_items)} bundles to final keys for field_id={request.field_id}",
        file=sys.stderr,
        flush=True,
    )
