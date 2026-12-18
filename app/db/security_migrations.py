from __future__ import annotations

from sqlalchemy import text
from app.db.session import engine


_OWNER_TABLES = (
    "documents", "article_pages", "datasets", "data_rows", "reviews", "ingestion_jobs",
    "research_projects", "research_studies",
)


def apply_owner_rls() -> None:
    """Add owner columns, conservatively assign legacy rows to the first admin, then enforce RLS.

    Existing unowned rows remain invisible to normal users. If no administrator exists,
    those rows are intentionally not made public; an administrator can reassign them later.
    """
    with engine.begin() as conn:
        for table in _OWNER_TABLES:
            conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN IF NOT EXISTS owner_user_id UUID REFERENCES users(id) ON DELETE SET NULL'))

        admin_id = conn.execute(text(
            "SELECT id FROM users WHERE is_admin = TRUE AND is_active = TRUE ORDER BY created_at LIMIT 1"
        )).scalar_one_or_none()
        if admin_id is not None:
            for table in ("documents", "datasets", "reviews", "ingestion_jobs"):
                conn.execute(text(f'UPDATE "{table}" SET owner_user_id = :owner WHERE owner_user_id IS NULL'),
                             {"owner": admin_id})
            conn.execute(text("""
                UPDATE article_pages p SET owner_user_id = d.owner_user_id
                FROM documents d WHERE p.document_id = d.id AND p.owner_user_id IS NULL
            """))
            conn.execute(text("""
                UPDATE data_rows r SET owner_user_id = d.owner_user_id
                FROM datasets d WHERE r.dataset_id = d.id AND r.owner_user_id IS NULL
            """))

        policies = {
            "documents": "owner_user_id",
            "article_pages": "owner_user_id",
            "datasets": "owner_user_id",
            "data_rows": "owner_user_id",
            "reviews": "owner_user_id",
            "ingestion_jobs": "owner_user_id",
            "research_projects": "owner_user_id",
            "research_studies": "owner_user_id",
            "audit_events": "actor_user_id",
        }
        for table, owner_column in policies.items():
            conn.execute(text(f'ALTER TABLE "{table}" ENABLE ROW LEVEL SECURITY'))
            conn.execute(text(f'ALTER TABLE "{table}" FORCE ROW LEVEL SECURITY'))
            conn.execute(text(f'DROP POLICY IF EXISTS tenant_scope ON "{table}"'))
            predicate = (
                "COALESCE(current_setting('app.is_admin', true) = 'true', false) "
                f"OR {owner_column} = NULLIF(current_setting('app.user_id', true), '')::uuid"
            )
            conn.execute(text(
                f'CREATE POLICY tenant_scope ON "{table}" USING ({predicate}) WITH CHECK ({predicate})'
            ))

        conn.execute(text("GRANT SELECT ON TABLE documents, article_pages, datasets, data_rows TO search4cure_web_ro"))
        conn.execute(text("GRANT SELECT ON TABLE documents, article_pages TO search4cure_content_ro"))
        conn.execute(text("GRANT SELECT ON TABLE datasets, data_rows TO search4cure_tabular_ro"))
        conn.execute(text("GRANT SELECT ON TABLE audit_events TO search4cure_web_ro"))
        conn.execute(text("GRANT SELECT ON TABLE ingestion_jobs TO search4cure_web_ro"))
        conn.execute(text("GRANT SELECT ON TABLE research_projects, research_studies TO search4cure_web_ro"))
