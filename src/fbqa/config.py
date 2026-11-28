"""One place for every setting. Each value can be overridden by an environment variable."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PDF_DIR = DATA_DIR / "pdfs"
RUNS_DIR = ROOT / "runs"
QUESTIONS_FILE = RAW_DIR / "financebench_merged.jsonl"

DATASET_URL = "https://huggingface.co/datasets/PatronusAI/financebench/resolve/main/financebench_merged.jsonl"
PDF_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/{doc_name}.pdf"

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://fbqa:fbqa@localhost:5433/fbqa")

# Retrieval
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
EMBED_DIM = 768
# bge models expect this prefix on queries (not on passages).
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "8"))

# Models
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "claude-sonnet-5-5")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "claude-opus-5-5")
ANSWER_EFFORT = os.getenv("ANSWER_EFFORT", "medium")
JUDGE_EFFORT = os.getenv("JUDGE_EFFORT", "medium")

# USD per 1M tokens (input, output). Source: Anthropic price list, cached 2026-11-03.
# Haiku 5.5 prices are for prompts up to 100K tokens; our prompts stay far below that.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Models that accept the server-side refusal fallback. Haiku 5.5 has none.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}

NUMERIC_TOLERANCE = 0.01  # ±1% relative error counts as correct
