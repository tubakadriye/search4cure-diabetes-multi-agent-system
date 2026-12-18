-- Executed once by the official PostgreSQL entrypoint as the bootstrap superuser.
-- The web app owns writes. MCP containers receive dedicated, SELECT-only roles.
\getenv app_password POSTGRES_APP_PASSWORD
\getenv web_ro_password POSTGRES_WEB_RO_PASSWORD
\getenv content_ro_password POSTGRES_CONTENT_RO_PASSWORD
\getenv tabular_ro_password POSTGRES_TABULAR_RO_PASSWORD
\getenv ingest_password POSTGRES_INGEST_PASSWORD
SELECT format('CREATE ROLE search4cure_app LOGIN PASSWORD %L', :'app_password') \gexec
SELECT format('CREATE ROLE search4cure_web_ro LOGIN PASSWORD %L', :'web_ro_password') \gexec
SELECT format('CREATE ROLE search4cure_content_ro LOGIN PASSWORD %L', :'content_ro_password') \gexec
SELECT format('CREATE ROLE search4cure_tabular_ro LOGIN PASSWORD %L', :'tabular_ro_password') \gexec
SELECT format('CREATE ROLE search4cure_ingest LOGIN PASSWORD %L', :'ingest_password') \gexec
ALTER DATABASE search4cure OWNER TO search4cure_app;
\connect search4cure
ALTER SCHEMA public OWNER TO search4cure_app;
CREATE EXTENSION IF NOT EXISTS vector;
GRANT CONNECT ON DATABASE search4cure TO search4cure_app, search4cure_web_ro, search4cure_content_ro, search4cure_tabular_ro, search4cure_ingest;
GRANT USAGE ON SCHEMA public TO search4cure_web_ro, search4cure_content_ro, search4cure_tabular_ro, search4cure_ingest;
