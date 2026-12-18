from __future__ import annotations

import uuid
import json
from pathlib import Path
from redis.asyncio import Redis
from app.config import QUARANTINE_DIR, INGESTION_QUEUE
from app.db.models import IngestionJob
from app.db.session import get_db


async def enqueue_file(redis: Redis, owner_user_id, file_name: str, file_type: str,
                       content: bytes, source_url: str | None = None,
                       external_id: str | None = None) -> str:
    job_id = uuid.uuid4()
    user_dir = (QUARANTINE_DIR / str(owner_user_id)).resolve()
    if not user_dir.is_relative_to(QUARANTINE_DIR.resolve()):
        raise ValueError("Invalid upload owner scope")
    user_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    stored_path = user_dir / f"{job_id}.payload"
    stored_path.write_bytes(content)
    stored_path.chmod(0o600)
    try:
        with get_db(user_id=owner_user_id) as db:
            db.add(IngestionJob(
                id=job_id, owner_user_id=owner_user_id, file_name=Path(file_name).name[:180],
                file_type=file_type, stored_path=str(stored_path), status="queued",
                source_url=source_url, external_id=external_id,
            ))
        await redis.rpush(INGESTION_QUEUE, json.dumps({
            "job_id": str(job_id), "owner_user_id": str(owner_user_id)
        }, separators=(",", ":")))
    except Exception:
        stored_path.unlink(missing_ok=True)
        # If the DB insert committed but Redis enqueue failed, mark the record terminal.
        try:
            with get_db(user_id=owner_user_id) as db:
                job = db.get(IngestionJob, job_id)
                if job is not None:
                    job.status = "failed"
                    job.error_code = "queue_unavailable"
        except Exception:
            pass
        raise
    return str(job_id)
