from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any
from PIL import Image
from sqlalchemy import select
from app.db.models import ArticlePage, DataRow, Dataset
from app.db.session import get_db_readonly
from app.services.embeddings import embed_text, embed_clip_text, embed_clip_image
from app.config import UPLOAD_DIR


def _require_user(user_id: str | uuid.UUID | None) -> uuid.UUID:
    if user_id is None:
        raise PermissionError("Authenticated user scope is required")
    try:
        return uuid.UUID(str(user_id))
    except ValueError as exc:
        raise PermissionError("Invalid authenticated user scope") from exc


def _article_result(page: ArticlePage) -> dict[str, Any]:
    doc = page.document
    citation = f"{doc.source_name}, p. {page.page_number}"
    if doc.source_url:
        citation += f", {doc.source_url}"
    return {
        "page_id": str(page.id), "document_id": str(doc.id), "title": doc.source_name,
        "page_number": page.page_number, "source_url": doc.source_url,
        "external_id": doc.external_id, "citation": citation,
        "page_text": (page.page_text or "")[:1800],
        "image_url": f"/api/pages/{page.id}/image" if page.image_path else None,
        "visual_summary": page.visual_summary, "local_image_path": page.image_path,
    }


def search_article_pages(query: str, user_id, is_admin: bool = False, limit: int = 5) -> list[dict[str, Any]]:
    uid = _require_user(user_id)
    vector = embed_text(query)
    with get_db_readonly(uid, is_admin) as db:
        stmt = (select(ArticlePage).where(ArticlePage.sbert_embedding.is_not(None))
                .order_by(ArticlePage.sbert_embedding.cosine_distance(vector)).limit(max(1, min(limit, 10))))
        return [_article_result(row) for row in db.scalars(stmt).all()]


def search_image_pages_by_text(query: str, user_id, is_admin: bool = False, limit: int = 5) -> list[dict[str, Any]]:
    uid = _require_user(user_id)
    vector = embed_clip_text(query)
    with get_db_readonly(uid, is_admin) as db:
        stmt = (select(ArticlePage).where(ArticlePage.clip_image_embedding.is_not(None))
                .order_by(ArticlePage.clip_image_embedding.cosine_distance(vector)).limit(max(1, min(limit, 10))))
        return [_article_result(row) for row in db.scalars(stmt).all()]


def search_image_pages_by_file_id(file_id: str, user_id, is_admin: bool = False, limit: int = 5) -> list[dict[str, Any]]:
    uid = _require_user(user_id)
    try:
        uuid.UUID(file_id)
    except ValueError as exc:
        raise ValueError("Invalid image file ID") from exc
    user_upload_dir = (UPLOAD_DIR / str(uid)).resolve()
    if not user_upload_dir.is_relative_to(UPLOAD_DIR.resolve()):
        raise FileNotFoundError("Uploaded query image was not found")
    candidates = list(user_upload_dir.glob(f"{file_id}.*"))
    if not candidates:
        raise FileNotFoundError("Uploaded query image was not found")
    image_path = candidates[0].resolve()
    if not image_path.is_relative_to(user_upload_dir) or not image_path.is_file():
        raise FileNotFoundError("Uploaded query image was not found")
    with Image.open(image_path) as img:
        vector = embed_clip_image(img)
    with get_db_readonly(uid, is_admin) as db:
        stmt = (select(ArticlePage).where(ArticlePage.clip_image_embedding.is_not(None))
                .order_by(ArticlePage.clip_image_embedding.cosine_distance(vector)).limit(max(1, min(limit, 10))))
        return [_article_result(row) for row in db.scalars(stmt).all()]


def search_tabular_records(query: str, user_id, is_admin: bool = False,
                           dataset_id: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
    uid = _require_user(user_id)
    vector = embed_text(query)
    with get_db_readonly(uid, is_admin) as db:
        stmt = select(DataRow).where(DataRow.embedding.is_not(None))
        if dataset_id:
            stmt = stmt.where(DataRow.dataset_id == uuid.UUID(dataset_id))
        stmt = stmt.order_by(DataRow.embedding.cosine_distance(vector)).limit(max(1, min(limit, 20)))
        rows = db.scalars(stmt).all()
        return [{"dataset_id": str(row.dataset_id), "dataset_name": row.dataset.file_name,
                 "record": row.row_data, "combined_info": row.combined_info[:1500]} for row in rows]


def get_dataset_schema(user_id, is_admin: bool = False, dataset_id: str | None = None) -> list[dict[str, Any]]:
    uid = _require_user(user_id)
    with get_db_readonly(uid, is_admin) as db:
        stmt = select(Dataset).order_by(Dataset.created_at.desc()).limit(30)
        if dataset_id:
            stmt = stmt.where(Dataset.id == uuid.UUID(dataset_id))
        return [{"dataset_id": str(ds.id), "file_name": ds.file_name, "columns": ds.columns,
                 "column_types": ds.column_types, "row_count": ds.row_count} for ds in db.scalars(stmt).all()]
