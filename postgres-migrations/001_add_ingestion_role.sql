-- Apply as PostgreSQL administrator to an existing Search4Cure database.
-- Run after setting POSTGRES_INGEST_PASSWORD in the postgres container environment.
\getenv ingest_password POSTGRES_INGEST_PASSWORD
SELECT format('CREATE ROLE search4cure_ingest LOGIN PASSWORD %L', :'ingest_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'search4cure_ingest')
\gexec
SELECT format('ALTER ROLE search4cure_ingest LOGIN PASSWORD %L', :'ingest_password')
\gexec
GRANT CONNECT ON DATABASE search4cure TO search4cure_ingest;
GRANT USAGE ON SCHEMA public TO search4cure_ingest;
GRANT INSERT ON TABLE documents, article_pages, datasets, data_rows TO search4cure_ingest;
GRANT SELECT (id) ON TABLE documents, article_pages, datasets, data_rows TO search4cure_ingest;
GRANT SELECT, UPDATE ON TABLE ingestion_jobs TO search4cure_ingest;
-- Deliberately do not grant DELETE, TRUNCATE, DDL, user/session or audit access.
