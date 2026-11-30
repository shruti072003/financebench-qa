"""Hand-label answers in the terminal, blind to the judge's verdict.

Usage:
    uv run python -m fbqa.evals.label

Keys (then Enter):  c = correct   i = incorrect   u = unsure (excluded from kappa)
                    w = show the system's working   b = undo the last label   q = save and quit
Add a note after the key if useful, for example:  i wrong year

Every label is saved immediately to data/judge_validation/labels.jsonl, so you can quit and
resume at any time. The judge's verdicts are in a separate file and are never shown here.
"""

import argparse
import json
import shutil
import textwrap
import time
from pathlib import Path

from fbqa import config

DIR = config.DATA_DIR / "judge_validation"

GUIDE = """
HOW TO LABEL (the same criteria the LLM judge was given)

Compare the SYSTEM ANSWER with the REFERENCE ANSWER, for what the QUESTION asks.

  CORRECT    if the answer agrees with the reference on every fact and number the question asks for.
             - Rounding differences of about 1% or less are fine.
             - Different but equal units are fine ("$1.58 billion" = "$1,577 million").
             - Extra detail is fine if it does not contradict the reference.
  INCORRECT  if it gives a wrong number, the wrong direction (increase vs decrease), misses the main
             fact the question asks for, or refuses / says the information is missing.
  UNSURE     if you cannot decide (for example the reference itself looks wrong). Add a note.

Judge agreement with the REFERENCE, not with your own knowledge of the company.
Work at your own pace; quit with q and resume later. About 30-60 seconds per item.
"""


def wrap(label: str, text: str, width: int) -> str:
    body = "\n".join(textwrap.fill(par, width - 4, initial_indent="    ", subsequent_indent="    ")
                     if par.strip() else "" for par in (text or "").split("\n"))
    return f"{label}\n{body}"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def save_all(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=str(DIR / "sample.jsonl"))
    ap.add_argument("--labels", default=str(DIR / "labels.jsonl"))
    args = ap.parse_args()
    sample, labels_path = load_jsonl(Path(args.sample)), Path(args.labels)
    labels = load_jsonl(labels_path)
    width = min(110, shutil.get_terminal_size((100, 30)).columns)

    print(GUIDE)
    done = {l["id"] for l in labels}
    todo = [s for s in sample if s["id"] not in done]
    print(f"{len(done)} of {len(sample)} labelled. {len(todo)} to go.\n")
    i = 0
    while i < len(todo):
        item = todo[i]
        n_done = len({l['id'] for l in labels})
        print("=" * width)
        print(f"Item {item['id']}   ({n_done + 1} of {len(sample)})")
        print(wrap("QUESTION:", item["question"], width))
        print(wrap("REFERENCE ANSWER:", item["reference"], width))
        print(wrap("SYSTEM ANSWER:", item["answer"], width))
        t0 = time.time()
        while True:
            raw = input("\n[c]orrect  [i]ncorrect  [u]nsure  [w]orking  [b]ack  [q]uit > ").strip()
            key, _, note = raw.partition(" ")
            key = key.lower()
            if key == "w":
                print(wrap("SYSTEM WORKING:", item["working"] or "(none)", width))
                continue
            if key == "q":
                print(f"Saved {len(labels)} labels to {labels_path}. Run again to continue.")
                return
            if key == "b":
                if not labels:
                    print("Nothing to undo.")
                    continue
                last = labels.pop()
                save_all(labels_path, labels)
                print(f"Removed the label for {last['id']}.")
                todo.insert(i, next(s for s in sample if s["id"] == last["id"]))
                break
            if key in ("c", "i", "u"):
                labels.append({"id": item["id"], "label": {"c": "correct", "i": "incorrect", "u": "unsure"}[key],
                               "note": note.strip(), "seconds": round(time.time() - t0, 1),
                               "labelled_at": time.strftime("%Y-%m-%d %H:%M:%S")})
                save_all(labels_path, labels)
                i += 1
                break
            print("Type c, i, u, w, b or q (then Enter).")
    print(f"\nAll {len(sample)} items labelled. Saved to {labels_path}.")
    print("Next: uv run python -m fbqa.evals.judge_agreement")


if __name__ == "__main__":
    main()
