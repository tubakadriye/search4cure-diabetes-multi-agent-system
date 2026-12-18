from __future__ import annotations

import time
from contextlib import contextmanager
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import OperationalError
from app.config import DATABASE_URL, READONLY_DATABASE_URL, READONLY_DB_ROLE
from app.db.base import Base
from app.db import models  # noqa: F401 - register model metadata

engine = create_engine(DATABASE_URL or READONLY_DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=5, pool_recycle=1800)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
readonly_engine = create_engine(READONLY_DATABASE_URL, pool_pre_ping=True, pool_size=3, max_overflow=3, pool_recycle=1800)
ReadOnlySessionLocal = sessionmaker(bind=readonly_engine, autoflush=False, expire_on_commit=False)



def verify_readonly_role(expected_role: str | None = None) -> str:
    """Fail startup if a retrieval service is accidentally using a privileged DB role."""
    expected = expected_role or READONLY_DB_ROLE
    with readonly_engine.connect() as conn:
        row = conn.execute(text("""
            SELECT r.rolname, r.rolsuper, r.rolcreaterole, r.rolcreatedb,
                   r.rolreplication, r.rolbypassrls,
                   pg_has_role(r.rolname, 'search4cure_app', 'MEMBER') AS inherits_app_role
            FROM pg_roles AS r
            WHERE r.rolname = current_user
        """)).mappings().one_or_none()
        if row is None:
            raise RuntimeError("Read-only database identity could not be verified")
        if expected and row["rolname"] != expected:
            raise RuntimeError("A retrieval service is using the wrong PostgreSQL role")
        privileged = any(row[key] for key in (
            "rolsuper", "rolcreaterole", "rolcreatedb", "rolreplication",
            "rolbypassrls", "inherits_app_role",
        ))
        if privileged:
            raise RuntimeError("A retrieval service database role has elevated privileges")
        return str(row["rolname"])

def init_db(retries: int = 20, delay: float = 2.0) -> None:
    last_error = None
    for _ in range(retries):
        try:
            # pgvector and the restricted retrieval role are provisioned by postgres-init/01-init.sql.
            with engine.begin() as conn:
                if not conn.scalar(text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")):
                    raise RuntimeError("PostgreSQL extension pgvector is not installed")
            Base.metadata.create_all(bind=engine)
            with engine.begin() as conn:
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_article_sbert_hnsw ON article_pages USING hnsw (sbert_embedding vector_cosine_ops)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_article_clip_image_hnsw ON article_pages USING hnsw (clip_image_embedding vector_cosine_ops)"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_data_rows_embedding_hnsw ON data_rows USING hnsw (embedding vector_cosine_ops)"))
                conn.execute(text("GRANT SELECT ON TABLE documents, article_pages, datasets, data_rows TO search4cure_web_ro"))
                conn.execute(text("GRANT SELECT ON TABLE research_projects, research_studies TO search4cure_web_ro"))
                conn.execute(text("GRANT SELECT ON TABLE documents, article_pages TO search4cure_content_ro"))
                conn.execute(text("GRANT SELECT ON TABLE datasets, data_rows TO search4cure_tabular_ro"))
                # The ingestion worker can create content and update only its own queue jobs.
                # It cannot read research content or change users, sessions, reviews or audit records.
                conn.execute(text("GRANT INSERT ON TABLE documents, article_pages, datasets, data_rows TO search4cure_ingest"))
                conn.execute(text("GRANT SELECT (id) ON TABLE documents, article_pages, datasets, data_rows TO search4cure_ingest"))
                conn.execute(text("GRANT SELECT, UPDATE ON TABLE ingestion_jobs TO search4cure_ingest"))
            verify_readonly_role("search4cure_web_ro")
            return
        except OperationalError as exc:
            last_error = exc
            time.sleep(delay)
    raise RuntimeError(f"Could not connect to PostgreSQL after {retries} attempts") from last_error


def set_rls_context(db: Session, user_id=None, is_admin: bool = False) -> None:
    """Set transaction-local identity claims consumed by PostgreSQL RLS policies."""
    db.execute(text("SELECT set_config('app.user_id', :user_id, true)"),
               {"user_id": str(user_id) if user_id else ""})
    db.execute(text("SELECT set_config('app.is_admin', :is_admin, true)"),
               {"is_admin": "true" if is_admin else "false"})


@contextmanager
def get_db(user_id=None, is_admin: bool = False) -> Session:
    db = SessionLocal()
    try:
        if user_id is not None or is_admin:
            set_rls_context(db, user_id, is_admin)
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def get_db_readonly(user_id=None, is_admin: bool = False) -> Session:
    db = ReadOnlySessionLocal()
    try:
        if user_id is not None or is_admin:
            set_rls_context(db, user_id, is_admin)
        yield db
        db.rollback()  # enforce read-only request lifecycle; DB role also has SELECT grants only
    finally:
        db.close()


def verify_ingestion_role() -> str:
    """Fail closed unless the worker uses its narrowly scoped PostgreSQL role."""
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT r.rolname, r.rolsuper, r.rolcreaterole, r.rolcreatedb,
                   r.rolreplication, r.rolbypassrls,
                   pg_has_role(r.rolname, 'search4cure_app', 'MEMBER') AS inherits_app_role,
                   has_table_privilege(r.rolname, 'documents', 'INSERT') AS can_insert_documents,
                   has_table_privilege(r.rolname, 'documents', 'DELETE') AS can_delete_documents,
                   has_table_privilege(r.rolname, 'ingestion_jobs', 'SELECT') AS can_read_jobs,
                   has_table_privilege(r.rolname, 'ingestion_jobs', 'UPDATE') AS can_update_jobs,
                   has_table_privilege(r.rolname, 'users', 'SELECT') AS can_read_users
            FROM pg_roles AS r WHERE r.rolname = current_user
        """)).mappings().one_or_none()
        if row is None or row["rolname"] != "search4cure_ingest":
            raise RuntimeError("Ingestion worker is using the wrong PostgreSQL role")
        privileged = any(row[key] for key in (
            "rolsuper", "rolcreaterole", "rolcreatedb", "rolreplication",
            "rolbypassrls", "inherits_app_role", "can_delete_documents", "can_read_users",
        ))
        if privileged or not row["can_insert_documents"] or not row["can_read_jobs"] or not row["can_update_jobs"]:
            raise RuntimeError("Ingestion worker database privileges are not least-privilege")
        return str(row["rolname"])
