#!/usr/bin/env bash
set -euo pipefail
: "${AGE_IDENTITY:?Set AGE_IDENTITY to the path of your age identity key}"
DB_BACKUP="${1:?Usage: scripts/verify_backup.sh backups/search4cure-TIMESTAMP.db.dump.age}"
STORAGE_BACKUP="${DB_BACKUP%.db.dump.age}.storage.tar.gz.age"
CHECKSUM_FILE="${DB_BACKUP%.db.dump.age}.sha256"
[[ -f "$STORAGE_BACKUP" && -f "$CHECKSUM_FILE" ]] || { echo "Matching storage archive/checksum file not found" >&2; exit 1; }
sha256sum --check "$CHECKSUM_FILE"
TMP_DB="$(mktemp)"
TMP_STORAGE="$(mktemp)"
trap 'rm -f "$TMP_DB" "$TMP_STORAGE"' EXIT
age -d -i "$AGE_IDENTITY" -o "$TMP_DB" "$DB_BACKUP"
pg_restore --list "$TMP_DB" >/dev/null
age -d -i "$AGE_IDENTITY" -o "$TMP_STORAGE" "$STORAGE_BACKUP"
tar -tzf "$TMP_STORAGE" >/dev/null
echo "Both encrypted archives decrypt; pg_restore and tar can read their catalogues."
