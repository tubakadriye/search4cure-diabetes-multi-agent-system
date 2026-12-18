from __future__ import annotations

import time
from pathlib import Path
from sqlalchemy import delete, select

from app.config import (
    DATA_RETENTION_DAYS, REVIEW_RETENTION_DAYS, PAGE_DIR, QUARANTINE_DIR,
    UPLOAD_DIR, AUDIT_RETENTION_DAYS,
)
from app.db.models import (
    ArticlePage, AuditEvent, DataRow, Dataset, Document, IngestionJob, Review, ResearchProject,
)
from app.db.session import get_db


def purge_expired_data() -> dict[str, int]:
    """Apply configured retention periods. Zero means disabled (production config forbids zero)."""
    now = time.time()
    counts = {"documents": 0, "datasets": 0, "reviews": 0, "research_projects": 0, "jobs": 0, "audit_events": 0}
    with get_db(is_admin=True) as db:
        if DATA_RETENTION_DAYS > 0:
            from datetime import datetime, timedelta, timezone
            cutoff = datetime.now(timezone.utc) - timedelta(days=DATA_RETENTION_DAYS)
            pages = db.scalars(select(ArticlePage).where(ArticlePage.created_at < cutoff)).all()
            stored_images = [Path(page.image_path) for page in pages if page.image_path]
            expired_docs = db.scalars(select(Document).where(Document.created_at < cutoff)).all()
            expired_datasets = db.scalars(select(Dataset).where(Dataset.created_at < cutoff)).all()
            counts["documents"] = len(expired_docs)
            counts["datasets"] = len(expired_datasets)
            for doc in expired_docs:
                db.delete(doc)
            for dataset in expired_datasets:
                db.delete(dataset)
            expired_projects = db.scalars(select(ResearchProject).where(ResearchProject.created_at < cutoff)).all()
            counts["research_projects"] = len(expired_projects)
            for project in expired_projects:
                db.delete(project)
            for image_path in stored_images:
                safe = image_path.resolve()
                if safe.is_relative_to(PAGE_DIR.resolve()):
                    safe.unlink(missing_ok=True)
        if REVIEW_RETENTION_DAYS > 0:
            from datetime import datetime, timedelta, timezone
            review_cutoff = datetime.now(timezone.utc) - timedelta(days=REVIEW_RETENTION_DAYS)
            result = db.execute(delete(Review).where(Review.created_at < review_cutoff))
            counts["reviews"] = result.rowcount or 0
        # Failed/finished queue metadata is operational data, not research content.
        from datetime import datetime, timedelta, timezone
        job_cutoff = datetime.now(timezone.utc) - timedelta(days=30)
        expired_jobs = db.scalars(select(IngestionJob).where(
            IngestionJob.created_at < job_cutoff,
            IngestionJob.status.in_(["completed", "failed", "rejected"]),
        )).all()
        for job in expired_jobs:
            try:
                Path(job.stored_path).unlink(missing_ok=True)
            except OSError:
                pass
            db.delete(job)
        counts["jobs"] = len(expired_jobs)
        # Audit evidence is retained for one year by default; configure AUDIT_RETENTION_DAYS explicitly.
        audit_cutoff = datetime.now(timezone.utc) - timedelta(days=max(30, AUDIT_RETENTION_DAYS))
        result = db.execute(delete(AuditEvent).where(AuditEvent.created_at < audit_cutoff))
        counts["audit_events"] = result.rowcount or 0

    # Temporary image-to-image query uploads are not retained as research documents.
    for base, pattern, ttl in ((UPLOAD_DIR, "*.*", 24 * 3600), (QUARANTINE_DIR, "*.payload", 7 * 86400)):
        for path in base.rglob(pattern):
            try:
                if path.is_file() and now - path.stat().st_mtime > ttl:
                    safe = path.resolve()
                    if safe.is_relative_to(base.resolve()):
                        safe.unlink(missing_ok=True)
            except OSError:
                continue
    return counts
