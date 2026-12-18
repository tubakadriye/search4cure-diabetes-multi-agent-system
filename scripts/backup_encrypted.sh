#!/usr/bin/env bash
set -euo pipefail

: "${BACKUP_AGE_RECIPIENT:?Set BACKUP_AGE_RECIPIENT to an age recipient public key}"
BACKUP_DIR="${BACKUP_DIR:-./backups}"
mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"
umask 077
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RAW_DB="$(mktemp)"
RAW_STORAGE="$(mktemp)"
trap 'rm -f "$RAW_DB" "$RAW_STORAGE"' EXIT

# Stop ingress and the worker briefly so PostgreSQL rows and local page/upload files
# represent a consistent application snapshot. PostgreSQL remains available.
docker compose stop web ingestion-worker
restart_services() { docker compose start ingestion-worker web >/dev/null 2>&1 || true; }
trap 'restart_services; rm -f "$RAW_DB" "$RAW_STORAGE"' EXIT

# Database archive (custom format) and the named local storage volume are encrypted separately.
docker compose exec -T postgres pg_dump -U postgres -Fc --no-owner --no-privileges search4cure > "$RAW_DB"
[[ -s "$RAW_DB" ]] || { echo "pg_dump produced an empty archive" >&2; exit 1; }

STORAGE_VOLUME="$(docker volume ls --filter label=com.docker.compose.volume=search4cure_storage --format '{{.Name}}' | head -n 1)"
[[ -n "$STORAGE_VOLUME" ]] || { echo "Could not locate the Compose search4cure_storage volume" >&2; exit 1; }
docker run --rm -v "$STORAGE_VOLUME:/source:ro" alpine:3.20 \
  sh -c 'tar -czf - -C /source .' > "$RAW_STORAGE"
[[ -s "$RAW_STORAGE" ]] || { echo "Storage archive is empty" >&2; exit 1; }

DB_OUT="$BACKUP_DIR/search4cure-$STAMP.db.dump.age"
STORAGE_OUT="$BACKUP_DIR/search4cure-$STAMP.storage.tar.gz.age"
age -r "$BACKUP_AGE_RECIPIENT" -o "$DB_OUT" "$RAW_DB"
age -r "$BACKUP_AGE_RECIPIENT" -o "$STORAGE_OUT" "$RAW_STORAGE"
sha256sum "$DB_OUT" "$STORAGE_OUT" > "$BACKUP_DIR/search4cure-$STAMP.sha256"
echo "Encrypted database backup: $DB_OUT"
echo "Encrypted storage backup:  $STORAGE_OUT"
echo "Keep the age identity key separately from these backup files."
