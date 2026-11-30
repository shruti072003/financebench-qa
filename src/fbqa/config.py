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
TOP_K = int(os.getenv("TOP_K", "16"))
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# Agent harness
AGENT_SEARCH_K = int(os.getenv("AGENT_SEARCH_K", "8"))          # snippets per search call
AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "10"))        # model turns
AGENT_MAX_TOOL_CALLS = int(os.getenv("AGENT_MAX_TOOL_CALLS", "16"))
AGENT_TIMEOUT_S = float(os.getenv("AGENT_TIMEOUT_S", "180"))

# Models. The provider is chosen from the model name: "gpt-..." -> OpenAI, "claude-..." -> Anthropic.
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "gpt-5.6-luna")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-5.6-terra")
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "gpt-5.6-luna")
VERIFIER_MODEL = os.getenv("VERIFIER_MODEL", "gpt-5.6-luna")  # consistency check
ANSWER_EFFORT = os.getenv("ANSWER_EFFORT", "medium")
JUDGE_EFFORT = os.getenv("JUDGE_EFFORT", "medium")

# USD per 1M tokens: input, cached input, output. Standard tier, short context.
# OpenAI: developers.openai.com/api/docs/pricing, read 2026-11-29.
# Anthropic: Anthropic price list, cached 2026-11-03 (cached input = 0.1 x input).
PRICES = {
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.6-sol": (4.00, 0.40, 20.00),
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5-mini": (0.25, 0.025, 2.00),
    "gpt-5-nano": (0.05, 0.005, 0.40),
    "claude-opus-5-5": (4.00, 0.40, 20.00),
    "claude-sonnet-5-5": (2.00, 0.20, 10.00),
    "claude-haiku-5-5": (0.10, 0.01, 0.50),
}
# Claude models that accept the server-side refusal fallback. Haiku 5.5 has none.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}

NUMERIC_TOLERANCE = 0.01  # ±1% relative error counts as correct
