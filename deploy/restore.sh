#!/bin/sh
# Runs once, when the database volume is empty (Postgres docker-entrypoint-initdb.d).
# Restores the index (documents, pages, chunks with embeddings) from the dump made by
# scripts/export_db.sh, so a new server does not need the 48-minute indexing run.
set -e
psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "CREATE EXTENSION IF NOT EXISTS vector"
pg_restore --no-owner --exit-on-error -U "$POSTGRES_USER" -d "$POSTGRES_DB" /docker-entrypoint-initdb.d/db.dump
echo "restore complete"
