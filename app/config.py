from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[1]
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", BASE_DIR / "storage")).resolve()
STORAGE_READONLY = os.getenv("STORAGE_READONLY", "false").lower() == "true"
UPLOAD_DIR = STORAGE_DIR / "uploads"
PAGE_DIR = STORAGE_DIR / "pages"
QUARANTINE_DIR = STORAGE_DIR / "quarantine"
if not STORAGE_READONLY:
    for _directory in (UPLOAD_DIR, PAGE_DIR, QUARANTINE_DIR):
        _directory.mkdir(parents=True, exist_ok=True)

APP_ENV = os.getenv("APP_ENV", "development").lower()
ALLOWED_HOSTS = [x.strip() for x in os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1,testserver").split(",") if x.strip()]
DATABASE_URL = os.getenv("DATABASE_URL", "")
READONLY_DATABASE_URL = os.getenv("READONLY_DATABASE_URL", DATABASE_URL or "postgresql+psycopg://invalid:invalid@127.0.0.1:5432/invalid")
READONLY_DB_ROLE = os.getenv("READONLY_DB_ROLE", "")
DATABASE_URL_CONFIGURED = bool(os.getenv("DATABASE_URL"))
_default_session_db_url = DATABASE_URL.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
if _default_session_db_url.startswith("postgresql://"):
    _default_session_db_url = _default_session_db_url.replace("postgresql://", "postgresql+asyncpg://", 1)
ADK_SESSION_DATABASE_URL = os.getenv("ADK_SESSION_DATABASE_URL", "").strip() or _default_session_db_url or (
    f"sqlite+aiosqlite:///{STORAGE_DIR / 'agent_sessions.db'}"
)
METRICS_TOKEN = os.getenv("METRICS_TOKEN", "")
OTEL_SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "search4cure-web")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
PUBLIC_ORIGIN = os.getenv("PUBLIC_ORIGIN", "").strip()
CADDY_DOMAIN = os.getenv("CADDY_DOMAIN", "").strip().lower()
SESSION_COOKIE_NAME = "__Host-search4cure_session" if os.getenv("COOKIE_SECURE", "true").lower() == "true" else "search4cure_session"
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true").lower() == "true"
SESSION_TTL_HOURS = int(os.getenv("SESSION_TTL_HOURS", "12"))
A2A_ARTICLE_TOKEN = os.getenv("A2A_ARTICLE_TOKEN", "")
A2A_IMAGE_TOKEN = os.getenv("A2A_IMAGE_TOKEN", "")
A2A_TABULAR_TOKEN = os.getenv("A2A_TABULAR_TOKEN", "")
MCP_ARTICLE_TOKEN = os.getenv("MCP_ARTICLE_TOKEN", "")
MCP_IMAGE_TOKEN = os.getenv("MCP_IMAGE_TOKEN", "")
MCP_TABULAR_TOKEN = os.getenv("MCP_TABULAR_TOKEN", "")

OIDC_ENABLED = os.getenv("OIDC_ENABLED", "false").lower() == "true"
OIDC_ISSUER = os.getenv("OIDC_ISSUER", "").rstrip("/")
OIDC_CLIENT_ID = os.getenv("OIDC_CLIENT_ID", "")
OIDC_CLIENT_SECRET = os.getenv("OIDC_CLIENT_SECRET", "")
OIDC_REDIRECT_URI = os.getenv("OIDC_REDIRECT_URI", "")
OIDC_ALLOWED_EMAILS = {x.strip().lower() for x in os.getenv("OIDC_ALLOWED_EMAILS", "").split(",") if x.strip()}
OIDC_REQUIRE_MFA = os.getenv("OIDC_REQUIRE_MFA", "true").lower() == "true"
OIDC_REQUIRED_ACR = os.getenv("OIDC_REQUIRED_ACR", "")
OIDC_MFA_AMR_VALUES = {x.strip().lower() for x in os.getenv("OIDC_MFA_AMR_VALUES", "mfa,otp,hwk,fido").split(",") if x.strip()}
LOCAL_PASSWORD_LOGIN_ENABLED = os.getenv("LOCAL_PASSWORD_LOGIN_ENABLED", "true").lower() == "true"

CLAMAV_HOST = os.getenv("CLAMAV_HOST", "clamav")
CLAMAV_PORT = int(os.getenv("CLAMAV_PORT", "3310"))
MALWARE_SCAN_REQUIRED = os.getenv("MALWARE_SCAN_REQUIRED", "true").lower() == "true"
INGESTION_QUEUE = os.getenv("INGESTION_QUEUE", "search4cure:ingestion")
DATA_RETENTION_DAYS = int(os.getenv("DATA_RETENTION_DAYS", "0"))
REVIEW_RETENTION_DAYS = int(os.getenv("REVIEW_RETENTION_DAYS", "0"))
AUDIT_RETENTION_DAYS = int(os.getenv("AUDIT_RETENTION_DAYS", "365"))
AUDIT_HASH_KEY = os.getenv("AUDIT_HASH_KEY", "")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen3-vl:4b")
ENABLE_VISION_SUMMARY = os.getenv("ENABLE_VISION_SUMMARY", "false").lower() == "true"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "40"))
MAX_UPLOAD_FILES = int(os.getenv("MAX_UPLOAD_FILES", "5"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "200"))
MAX_PDF_TOTAL_PIXELS = int(os.getenv("MAX_PDF_TOTAL_PIXELS", "100000000"))
MAX_PDF_RENDERED_MB = int(os.getenv("MAX_PDF_RENDERED_MB", "150"))
MAX_TABULAR_ROWS = int(os.getenv("MAX_TABULAR_ROWS", "10000"))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "20000000"))
MAX_XLSX_UNCOMPRESSED_MB = int(os.getenv("MAX_XLSX_UNCOMPRESSED_MB", "150"))

APP_NAME = "Search4Cure.AI"
ADK_APP_NAME = "search4cure"
MCP_ARTICLE_URL = os.getenv("MCP_ARTICLE_URL", "http://mcp-article:9001/mcp")
MCP_IMAGE_URL = os.getenv("MCP_IMAGE_URL", "http://mcp-image:9002/mcp")
MCP_TABULAR_URL = os.getenv("MCP_TABULAR_URL", "http://mcp-tabular:9003/mcp")
A2A_ARTICLE_URL = os.getenv("A2A_ARTICLE_URL", "http://article-agent:8101/")
A2A_IMAGE_URL = os.getenv("A2A_IMAGE_URL", "http://image-agent:8102/")
A2A_TABULAR_URL = os.getenv("A2A_TABULAR_URL", "http://tabular-agent:8103/")


def validate_runtime_config() -> None:
    if not 1 <= SESSION_TTL_HOURS <= 24:
        raise RuntimeError("SESSION_TTL_HOURS must be between 1 and 24")
    if not 1 <= MAX_UPLOAD_MB <= 100 or not 1 <= MAX_UPLOAD_FILES <= 10:
        raise RuntimeError("Upload size/file count limits are outside the allowed safety range")
    if not 1 <= MAX_PDF_PAGES <= 500 or not 1 <= MAX_TABULAR_ROWS <= 50000:
        raise RuntimeError("PDF page or tabular row limits are outside the allowed safety range")
    if not 1_000_000 <= MAX_PDF_TOTAL_PIXELS <= 150_000_000 or not 10 <= MAX_PDF_RENDERED_MB <= 200:
        raise RuntimeError("Aggregate PDF rendering limits are outside the allowed safety range")
    if not 100_000 <= MAX_IMAGE_PIXELS <= 20_000_000 or not 1 <= MAX_XLSX_UNCOMPRESSED_MB <= 300:
        raise RuntimeError("Image/spreadsheet parser limits are outside the allowed safety range")
    if not DATABASE_URL_CONFIGURED or not DATABASE_URL or "REPLACE_WITH" in DATABASE_URL or "CHANGE_ME" in DATABASE_URL:
        raise RuntimeError("DATABASE_URL must contain a real, non-placeholder database credential")
    if not (ADK_SESSION_DATABASE_URL.startswith("postgresql+asyncpg://")
            or ADK_SESSION_DATABASE_URL.startswith("sqlite+aiosqlite://")):
        raise RuntimeError("ADK_SESSION_DATABASE_URL must use PostgreSQL asyncpg or SQLite aiosqlite")
    if METRICS_TOKEN and (len(METRICS_TOKEN) < 32 or "CHANGE_ME" in METRICS_TOKEN):
        raise RuntimeError("METRICS_TOKEN must be a unique random secret of at least 32 characters")
    if "REPLACE_WITH" in READONLY_DATABASE_URL or "CHANGE_ME" in READONLY_DATABASE_URL:
        raise RuntimeError("READONLY_DATABASE_URL must contain a real, non-placeholder credential")
    if READONLY_DB_ROLE != "search4cure_web_ro":
        raise RuntimeError("The web app must use the dedicated search4cure_web_ro database role for reads")
    if "REPLACE_WITH" in REDIS_URL or "CHANGE_ME" in REDIS_URL:
        raise RuntimeError("REDIS_URL must contain a real, non-placeholder Redis credential")
    from urllib.parse import urlsplit
    redis_password = urlsplit(REDIS_URL).password
    if not redis_password or len(redis_password) < 32:
        raise RuntimeError("REDIS_URL must use a Redis password with at least 32 characters")
    bootstrap_password = os.getenv("BOOTSTRAP_ADMIN_PASSWORD", "")
    if not bootstrap_password or len(bootstrap_password) < 14 or "CHANGE_ME" in bootstrap_password:
        raise RuntimeError("Set a unique BOOTSTRAP_ADMIN_PASSWORD of at least 14 characters")
    bootstrap_email = os.getenv("BOOTSTRAP_ADMIN_EMAIL", "").strip()
    if not bootstrap_email or "example.local" in bootstrap_email:
        raise RuntimeError("Set BOOTSTRAP_ADMIN_EMAIL to your own administrator email")
    for token_name, token_value in {
        "A2A_ARTICLE_TOKEN": A2A_ARTICLE_TOKEN,
        "A2A_IMAGE_TOKEN": A2A_IMAGE_TOKEN,
        "A2A_TABULAR_TOKEN": A2A_TABULAR_TOKEN,
    }.items():
        if not token_value or len(token_value) < 32:
            raise RuntimeError(f"Set {token_name} to a unique random secret of at least 32 characters")
    if len({A2A_ARTICLE_TOKEN, A2A_IMAGE_TOKEN, A2A_TABULAR_TOKEN}) != 3:
        raise RuntimeError("Each A2A specialist must use a different bearer token")
    for token_name, token_value in {
        "MCP_ARTICLE_TOKEN": MCP_ARTICLE_TOKEN,
        "MCP_IMAGE_TOKEN": MCP_IMAGE_TOKEN,
        "MCP_TABULAR_TOKEN": MCP_TABULAR_TOKEN,
    }.items():
        if not token_value or len(token_value) < 32:
            raise RuntimeError(f"Set {token_name} to a unique random secret of at least 32 characters")
    if len({MCP_ARTICLE_TOKEN, MCP_IMAGE_TOKEN, MCP_TABULAR_TOKEN}) != 3:
        raise RuntimeError("Each MCP server must use a different scope-signing secret")
    if len({A2A_ARTICLE_TOKEN, A2A_IMAGE_TOKEN, A2A_TABULAR_TOKEN,
            MCP_ARTICLE_TOKEN, MCP_IMAGE_TOKEN, MCP_TABULAR_TOKEN}) != 6:
        raise RuntimeError("A2A transport credentials and MCP scope-signing secrets must all be unique")
    if DATA_RETENTION_DAYS < 0 or REVIEW_RETENTION_DAYS < 0 or AUDIT_RETENTION_DAYS < 30:
        raise RuntimeError("Retention periods are outside the allowed safety range")
    if APP_ENV == "production" and len(AUDIT_HASH_KEY) < 32:
        raise RuntimeError("Set AUDIT_HASH_KEY to a separate random secret of at least 32 characters")
    if MALWARE_SCAN_REQUIRED and (not CLAMAV_HOST or not 1 <= CLAMAV_PORT <= 65535):
        raise RuntimeError("A valid private ClamAV endpoint is required when malware scanning is enforced")
    if OIDC_ENABLED:
        if not OIDC_ISSUER.startswith("https://") or not OIDC_CLIENT_ID or not OIDC_CLIENT_SECRET or not OIDC_REDIRECT_URI.startswith("https://"):
            raise RuntimeError("OIDC requires an HTTPS issuer, client credentials and HTTPS callback URL")
        if not OIDC_ALLOWED_EMAILS:
            raise RuntimeError("OIDC_ALLOWED_EMAILS must explicitly allow the identities permitted to sign in")
        if OIDC_REQUIRE_MFA and not (OIDC_REQUIRED_ACR or OIDC_MFA_AMR_VALUES):
            raise RuntimeError("Configure OIDC_REQUIRED_ACR or OIDC_MFA_AMR_VALUES to enforce MFA")
    if APP_ENV == "production":
        if not METRICS_TOKEN:
            raise RuntimeError("Set METRICS_TOKEN to protect the production metrics endpoint")
        if not OIDC_ENABLED:
            raise RuntimeError("OIDC must be enabled in production; use a managed identity provider")
        if not OIDC_REQUIRE_MFA:
            raise RuntimeError("OIDC_REQUIRE_MFA must be true in production")
        if LOCAL_PASSWORD_LOGIN_ENABLED:
            raise RuntimeError("Disable local password login in production")
        if not OIDC_ALLOWED_EMAILS:
            raise RuntimeError("An explicit OIDC_ALLOWED_EMAILS allowlist is required in production")
        if DATA_RETENTION_DAYS == 0 or REVIEW_RETENTION_DAYS == 0:
            raise RuntimeError("Set explicit DATA_RETENTION_DAYS and REVIEW_RETENTION_DAYS in production")
        if not MALWARE_SCAN_REQUIRED:
            raise RuntimeError("MALWARE_SCAN_REQUIRED must be true in production")
    expected_a2a = [
        (A2A_ARTICLE_URL, "article-agent", 8101),
        (A2A_IMAGE_URL, "image-agent", 8102),
        (A2A_TABULAR_URL, "tabular-agent", 8103),
    ]
    for endpoint, expected_host, expected_port in expected_a2a:
        parts = urlsplit(endpoint)
        try:
            valid_port = parts.port == expected_port
        except ValueError:
            valid_port = False
        if (parts.scheme != "http" or parts.hostname != expected_host or not valid_port
                or parts.username or parts.password or parts.query or parts.fragment or parts.path != "/"):
            raise RuntimeError("A2A URLs must use the configured private agent DNS names and ports")
    ollama_parts = urlsplit(OLLAMA_BASE_URL)
    try:
        ollama_port = ollama_parts.port
    except ValueError:
        ollama_port = None
    if (ollama_parts.scheme != "http" or ollama_parts.hostname != "ollama"
            or ollama_port != 11434 or ollama_parts.path not in {"", "/"}
            or ollama_parts.username or ollama_parts.password or ollama_parts.query or ollama_parts.fragment):
        raise RuntimeError("OLLAMA_BASE_URL must point to the private Ollama service")
    if APP_ENV == "production" and not COOKIE_SECURE:
        raise RuntimeError("COOKIE_SECURE must be true in production")
    if APP_ENV == "production":
        if not PUBLIC_ORIGIN.startswith("https://"):
            raise RuntimeError("PUBLIC_ORIGIN must be the canonical HTTPS origin in production")
        public_parts = urlsplit(PUBLIC_ORIGIN)
        if not public_parts.hostname or public_parts.path not in {"", "/"} or public_parts.query or public_parts.fragment:
            raise RuntimeError("PUBLIC_ORIGIN must contain only the HTTPS scheme, host and optional port")
        if "*" in ALLOWED_HOSTS or public_parts.hostname not in ALLOWED_HOSTS:
            raise RuntimeError("ALLOWED_HOSTS must explicitly contain the production PUBLIC_ORIGIN host")
        if not CADDY_DOMAIN or CADDY_DOMAIN != public_parts.hostname.lower():
            raise RuntimeError("CADDY_DOMAIN must exactly match the production PUBLIC_ORIGIN hostname")
        callback_parts = urlsplit(OIDC_REDIRECT_URI)
        expected_callback = (public_parts.scheme, public_parts.hostname, public_parts.port or 443)
        actual_callback = (callback_parts.scheme, callback_parts.hostname, callback_parts.port or 443)
        if (actual_callback != expected_callback or callback_parts.path != "/auth/oidc/callback"
                or callback_parts.query or callback_parts.fragment or callback_parts.username or callback_parts.password):
            raise RuntimeError("OIDC_REDIRECT_URI must be the exact public callback URL on PUBLIC_ORIGIN")
