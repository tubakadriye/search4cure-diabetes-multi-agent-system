from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from redis.asyncio import Redis
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from app.config import REDIS_URL, INGESTION_QUEUE, QUARANTINE_DIR
from app.db.models import IngestionJob
from app.db.session import get_db, verify_ingestion_role
from app.security.clamav import scan_bytes
from app.ingestion.file_utils import validate_upload_payload
from app.ingestion.pipeline import ingest_pdf_bytes, ingest_image_bytes, ingest_tabular_bytes


def _load_job(job_id: str, owner_id):
    """Load a queue item only inside the authenticated tenant's DB scope."""
    with get_db(user_id=owner_id) as db:
        job = db.get(IngestionJob, job_id)
        if job is None or str(job.owner_user_id) != str(owner_id):
            return None
        return job


def _set_job_status(job_id: str, owner_id, status: str, result=None, error_code=None) -> None:
    with get_db(user_id=owner_id) as db:
        job = db.get(IngestionJob, job_id)
        if job:
            job.status = status
            job.result = result
            job.error_code = error_code


def process_job(job_id: str, owner_id) -> None:
    job = _load_job(job_id, owner_id)
    if job is None or job.status not in {"queued", "processing"}:
        return
    owner_id = job.owner_user_id
    path = Path(job.stored_path).resolve()
    owner_dir = (QUARANTINE_DIR / str(owner_id)).resolve()
    if not path.is_relative_to(owner_dir) or not path.is_file():
        _set_job_status(job_id, owner_id, "failed", error_code="quarantine_file_missing")
        return
    _set_job_status(job_id, owner_id, "processing")
    try:
        content = path.read_bytes()
        validate_upload_payload(job.file_name, content)
        scan_bytes(content)
        if job.file_type == "pdf":
            result = ingest_pdf_bytes(job.file_name, content, job.source_url, job.external_id, owner_id)
            result["type"] = "pdf"
        elif job.file_type == "image":
            result = ingest_image_bytes(job.file_name, content, owner_id)
            result["type"] = "image"
        elif job.file_type == "tabular":
            result = ingest_tabular_bytes(job.file_name, content, owner_id)
            result["type"] = "dataset"
        else:
            raise ValueError("unsupported_file_type")
        _set_job_status(job_id, owner_id, "completed", result=result)
    except ValueError as exc:
        code = "malware_detected" if "Malware detected" in str(exc) else "invalid_or_unsafe_file"
        _set_job_status(job_id, owner_id, "rejected", error_code=code)
    except Exception:
        _set_job_status(job_id, owner_id, "failed", error_code="ingestion_failed")
    finally:
        path.unlink(missing_ok=True)


async def worker_loop() -> None:
    # Schema/bootstrap migrations are owned by the web deployment, not the worker.
    redis = Redis.from_url(REDIS_URL, encoding="utf-8", decode_responses=True,
                           socket_connect_timeout=5, socket_timeout=10)
    await redis.ping()
    try:
        await run_in_threadpool(verify_ingestion_role)
        while True:
            item = await redis.blpop(INGESTION_QUEUE, timeout=5)
            if not item:
                continue
            _, raw_job = item
            try:
                payload = json.loads(raw_job)
                job_id = str(uuid.UUID(payload["job_id"]))
                owner_id = str(uuid.UUID(payload["owner_user_id"]))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                # Malformed/poisoned queue item: discard without touching tenant data.
                continue
            await run_in_threadpool(process_job, job_id, owner_id)
    finally:
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(worker_loop())
