from __future__ import annotations

import getpass
import os
import re
import secrets
import tempfile
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
SECRET_NAMES = (
    "AUDIT_HASH_KEY",
    "POSTGRES_ADMIN_PASSWORD",
    "POSTGRES_APP_PASSWORD",
    "POSTGRES_WEB_RO_PASSWORD",
    "POSTGRES_CONTENT_RO_PASSWORD",
    "POSTGRES_TABULAR_RO_PASSWORD",
    "POSTGRES_INGEST_PASSWORD",
    "REDIS_PASSWORD",
    "A2A_ARTICLE_TOKEN",
    "A2A_IMAGE_TOKEN",
    "A2A_TABULAR_TOKEN",
    "MCP_ARTICLE_TOKEN",
    "MCP_IMAGE_TOKEN",
    "MCP_TABULAR_TOKEN",
    "METRICS_TOKEN",
)


def _is_placeholder(value: str) -> bool:
    return not value or "CHANGE_ME" in value or "REPLACE_WITH" in value


def _read_values(lines: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def _set_value(lines: list[str], key: str, value: str) -> None:
    prefix = f"{key}="
    found = False
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            lines[index] = f"{prefix}{value}\n"
            found = True
    if not found:
        lines.append(f"{prefix}{value}\n")


def _prompt_admin_email(current: str) -> str:
    email = current.strip()
    if not email or "example.local" in email.lower():
        email = input("Administrator email for local sign-in: ").strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise SystemExit("Please enter a valid administrator email address.")
    return email


def _prompt_admin_password(current: str) -> str:
    if not _is_placeholder(current):
        if len(current) < 14:
            raise SystemExit("Existing BOOTSTRAP_ADMIN_PASSWORD must be at least 14 characters.")
        return current
    while True:
        password = getpass.getpass("Choose a local admin password (at least 14 characters): ")
        confirmation = getpass.getpass("Re-enter the local admin password: ")
        if len(password) < 14:
            print("Password is too short; use at least 14 characters.")
        elif password != confirmation:
            print("The passwords did not match; try again.")
        else:
            return password


def main() -> None:
    if not ENV_FILE.is_file():
        raise SystemExit(".env was not found. First copy .env.example to .env in the project folder.")

    lines = ENV_FILE.read_text(encoding="utf-8").splitlines(keepends=True)
    values = _read_values(lines)
    generated = []
    for name in SECRET_NAMES:
        value = values.get(name, "")
        if _is_placeholder(value):
            value = secrets.token_hex(32)
            generated.append(name)
        _set_value(lines, name, value)
        values[name] = value

    app_password = quote(values["POSTGRES_APP_PASSWORD"], safe="")
    web_ro_password = quote(values["POSTGRES_WEB_RO_PASSWORD"], safe="")
    content_ro_password = quote(values["POSTGRES_CONTENT_RO_PASSWORD"], safe="")
    tabular_ro_password = quote(values["POSTGRES_TABULAR_RO_PASSWORD"], safe="")
    ingest_password = quote(values["POSTGRES_INGEST_PASSWORD"], safe="")
    redis_password = quote(values["REDIS_PASSWORD"], safe="")

    connection_strings = {
        "DATABASE_URL": f"postgresql+psycopg://search4cure_app:{app_password}@postgres:5432/search4cure",
        "ADK_SESSION_DATABASE_URL": f"postgresql+asyncpg://search4cure_app:{app_password}@postgres:5432/search4cure",
        "WEB_READONLY_DATABASE_URL": f"postgresql+psycopg://search4cure_web_ro:{web_ro_password}@postgres:5432/search4cure",
        "CONTENT_READONLY_DATABASE_URL": f"postgresql+psycopg://search4cure_content_ro:{content_ro_password}@postgres:5432/search4cure",
        "TABULAR_READONLY_DATABASE_URL": f"postgresql+psycopg://search4cure_tabular_ro:{tabular_ro_password}@postgres:5432/search4cure",
        "INGEST_DATABASE_URL": f"postgresql+psycopg://search4cure_ingest:{ingest_password}@postgres:5432/search4cure",
        "REDIS_URL": f"redis://:{redis_password}@redis:6379/0",
    }
    for name, value in connection_strings.items():
        _set_value(lines, name, value)

    admin_email = _prompt_admin_email(values.get("BOOTSTRAP_ADMIN_EMAIL", ""))
    admin_password = _prompt_admin_password(values.get("BOOTSTRAP_ADMIN_PASSWORD", ""))
    _set_value(lines, "BOOTSTRAP_ADMIN_EMAIL", admin_email)
    _set_value(lines, "BOOTSTRAP_ADMIN_PASSWORD", admin_password)

    fd, temp_path = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=ROOT, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.writelines(lines)
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, ENV_FILE)
        os.chmod(ENV_FILE, 0o600)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    print(f"Updated {ENV_FILE.name} securely.")
    print(f"Generated {len(generated)} missing/placeholder secrets; retained existing valid secrets.")
    print("Updated all database and Redis connection strings to match those secrets.")
    print("Admin password was entered without echo and is not printed. Keep it safe for sign-in.")
    print("Do not share or commit .env.")


if __name__ == "__main__":
    main()
