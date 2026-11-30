"""Postgres connection and schema. One database holds text, vectors and the keyword index."""

import psycopg
from pgvector.psycopg import register_vector

from fbqa import config

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_name   text PRIMARY KEY,
    company    text,
    doc_type   text,
    doc_period int,
    num_pages  int
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    doc_name    text NOT NULL REFERENCES documents(doc_name) ON DELETE CASCADE,
    page        int  NOT NULL,          -- 0-indexed, same as FinanceBench evidence_page_num
    chunk_index int  NOT NULL,          -- position of the chunk on its page
    text        text NOT NULL,
    embedding   vector({config.EMBED_DIM}),
    -- Keyword index for hybrid search. Postgres keeps it up to date.
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

-- Full text of every page, for "small-to-big" retrieval: search finds small chunks,
-- the model reads the whole page they come from.
CREATE TABLE IF NOT EXISTS pages (
    doc_name text NOT NULL REFERENCES documents(doc_name) ON DELETE CASCADE,
    page     int  NOT NULL,
    text     text NOT NULL,
    PRIMARY KEY (doc_name, page)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc_page ON chunks (doc_name, page);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
