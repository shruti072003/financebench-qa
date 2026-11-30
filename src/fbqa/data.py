"""Load FinanceBench questions and download the filing PDFs they refer to.

Usage:
    uv run python -m fbqa.data download
"""

import json
import sys
import urllib.request
from dataclasses import dataclass, field

from fbqa import config


@dataclass
class Evidence:
    doc_name: str
    page: int  # 0-indexed page in the PDF (FinanceBench's evidence_page_num)
    text: str


@dataclass
class Question:
    id: str
    company: str
    doc_name: str
    doc_type: str
    doc_period: int
    question: str
    answer: str
    question_type: str  # metrics-generated | domain-relevant | novel-generated
    question_reasoning: str | None
    evidence: list[Evidence] = field(default_factory=list)
    expected: str | None = None  # unanswerable set only: "refuse" or "correct_premise"

    @property
    def evidence_pages(self) -> set[tuple[str, int]]:
        return {(e.doc_name, e.page) for e in self.evidence}


def load_questions(path=config.QUESTIONS_FILE) -> list[Question]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: uv run python -m fbqa.data download")
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        out.append(
            Question(
                id=r["financebench_id"],
                company=r["company"],
                doc_name=r["doc_name"],
                doc_type=r["doc_type"],
                doc_period=int(r["doc_period"]),
                question=r["question"],
                answer=str(r["answer"]),
                question_type=r["question_type"],
                question_reasoning=r.get("question_reasoning"),
                evidence=[
                    Evidence(e["doc_name"], int(e["evidence_page_num"]), e["evidence_text"])
                    for e in r["evidence"]
                ],
            )
        )
    return out


UNANSWERABLE_FILE = config.DATA_DIR / "unanswerable.jsonl"


def load_unanswerable(path=UNANSWERABLE_FILE) -> list[Question]:
    """Questions the filings cannot answer. `answer` holds the reason, for the judge."""
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        out.append(Question(id=r["id"], company=r["company"], doc_name="", doc_type="", doc_period=0,
                            question=r["question"], answer=r["reason"], question_type=r["type"],
                            question_reasoning=None, evidence=[], expected=r["expected"]))
    return out


def _fetch(url: str, dest) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 16):
            f.write(chunk)
    tmp.rename(dest)  # rename only after a full download, so a crash leaves no half file


def download() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    if not config.QUESTIONS_FILE.exists():
        print("Downloading questions ...")
        _fetch(config.DATASET_URL, config.QUESTIONS_FILE)
    qs = load_questions()
    docs = sorted({e.doc_name for q in qs for e in q.evidence} | {q.doc_name for q in qs})
    missing = [d for d in docs if not (config.PDF_DIR / f"{d}.pdf").exists()]
    print(f"{len(qs)} questions, {len(docs)} documents, {len(missing)} to download")
    for i, d in enumerate(missing, 1):
        print(f"  [{i}/{len(missing)}] {d}")
        _fetch(config.PDF_URL.format(doc_name=d), config.PDF_DIR / f"{d}.pdf")


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    else:
        print(__doc__)
