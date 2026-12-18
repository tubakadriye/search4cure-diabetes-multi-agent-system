#!/usr/bin/env bash
set -euo pipefail
: "${AGE_IDENTITY:?Set AGE_IDENTITY to the path of your age identity key}"
: "${RESTORE_TEST_DATABASE:?Set RESTORE_TEST_DATABASE to a disposable database ending in _test or _restore}"
[[ "$RESTORE_TEST_DATABASE" =~ (_test|_restore)$ ]] || { echo "Refusing to restore into a non-test database" >&2; exit 1; }
DB_BACKUP="${1:?Usage: scripts/restore_drill.sh backups/search4cure-TIMESTAMP.db.dump.age}"
STORAGE_BACKUP="${DB_BACKUP%.db.dump.age}.storage.tar.gz.age"
[[ -f "$STORAGE_BACKUP" ]] || { echo "Matching storage backup not found" >&2; exit 1; }
TMP_DB="$(mktemp)"
TMP_STORAGE="$(mktemp)"
TMP_DIR="$(mktemp -d)"
trap 'rm -f "$TMP_DB" "$TMP_STORAGE"; rm -rf "$TMP_DIR"' EXIT
age -d -i "$AGE_IDENTITY" -o "$TMP_DB" "$DB_BACKUP"
pg_restore --clean --if-exists --no-owner --no-privileges --dbname="$RESTORE_TEST_DATABASE" "$TMP_DB"
age -d -i "$AGE_IDENTITY" -o "$TMP_STORAGE" "$STORAGE_BACKUP"
tar -xzf "$TMP_STORAGE" -C "$TMP_DIR" --no-same-owner --no-same-permissions
printf 'Database restore completed into %s. Storage files extracted into a temporary directory.\n' "$RESTORE_TEST_DATABASE"
printf 'Run application-level row, image and document checks before declaring disaster recovery successful.\n'
