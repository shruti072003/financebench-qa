"""Parse every PDF, embed every chunk, and write both to Postgres.

Usage:
    uv run python -m fbqa.ingest.build_index            # index new documents only
    uv run python -m fbqa.ingest.build_index --rebuild  # drop everything and start again
"""

import argparse
import time

from tqdm import tqdm

from fbqa import config, db
from fbqa.data import load_questions
from fbqa.ingest.pdf import chunk_pdf
from fbqa.retrieval.embed import embed_passages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    conn = db.connect()
    if args.rebuild:
        conn.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS documents;")
    db.init_schema(conn)

    meta = {q.doc_name: q for q in load_questions()}
    done = {r[0] for r in conn.execute("SELECT doc_name FROM documents")}
    pdfs = sorted(p for p in config.PDF_DIR.glob("*.pdf") if p.stem not in done)
    print(f"{len(done)} documents already indexed, {len(pdfs)} to index")

    t0, n_chunks = time.time(), 0
    for path in tqdm(pdfs, unit="doc"):
        n_pages, chunks = chunk_pdf(path)
        vecs = embed_passages([c.text for c in chunks])
        q = meta.get(path.stem)
        # One transaction per document: a crash never leaves a half-indexed document.
        with conn.transaction():
            conn.execute(
                "INSERT INTO documents VALUES (%s, %s, %s, %s, %s)",
                (path.stem, q.company if q else None, q.doc_type if q else None,
                 q.doc_period if q else None, n_pages),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (doc_name, page, chunk_index, text, embedding) VALUES (%s, %s, %s, %s, %s)",
                    [(c.doc_name, c.page, c.chunk_index, c.text, v) for c, v in zip(chunks, vecs)],
                )
        n_chunks += len(chunks)
    print(f"Indexed {n_chunks} chunks in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
