#!/bin/sh
# Dump the index (documents, pages, chunks + embeddings) from the local database to data/db.dump.
set -e
cd "$(dirname "$0")/.."
docker compose exec -T db pg_dump -U fbqa -Fc -t documents -t pages -t chunks fbqa > data/db.dump
ls -lh data/db.dump
