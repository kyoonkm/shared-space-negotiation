"""Turn the hand-reviewed Kinetics CSV into the filtered activity list (standard library only).

Keeps rows whose human_decision is "keep" (a "no" row may be overridden to keep). Every yes,
uncertain, or error row must have human_decision "keep" or "drop". protected_state comes from
the hand-filled human_protected column (true/false, empty means false).

    python src/data/finalize_kinetics.py [--review PATH] [--out PATH]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEW_PATH = ROOT / "data/derived/kinetics700_review.csv"
OUT_PATH = ROOT / "data/derived/kinetics700_filtered.json"

HUMAN_DECISIONS = ("keep", "drop")
HUMAN_PROTECTED = {"": False, "false": False, "true": True}
MUST_REVIEW = ("yes", "uncertain", "error")


def finalize(rows):
    """Return the kept activities, or raise ValueError listing every row that blocks finalizing."""
    problems = []
    kept = []
    for i, row in enumerate(rows, start=2):  # line 1 is the header
        human = (row.get("human_decision") or "").strip().lower()
        if row["decision"] in MUST_REVIEW and not human:
            problems.append(f"line {i} ({row['label']!r}, {row['decision']}): human_decision is empty")
            continue
        if human and human not in HUMAN_DECISIONS:
            problems.append(f"line {i} ({row['label']!r}): human_decision {human!r} is not keep or drop")
            continue
        if human != "keep":
            continue
        protected = (row.get("human_protected") or "").strip().lower()
        if protected not in HUMAN_PROTECTED:
            problems.append(f"line {i} ({row['label']!r}): human_protected {protected!r} is not true or false")
            continue
        phrase = (row.get("human_phrase") or "").strip() or row["normalized_phrase"].strip()
        if not phrase:
            problems.append(f"line {i} ({row['label']!r}): kept but has no phrase; fill human_phrase")
            continue
        kept.append({
            "label": row["label"],
            "phrase": phrase,
            "judge_decision": row["decision"],
            "protected_state": HUMAN_PROTECTED[protected],
            "human_note": (row.get("human_note") or "").strip(),
        })
    if problems:
        raise ValueError(f"{len(problems)} row(s) need attention:\n  " + "\n  ".join(problems))
    return kept


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", type=Path, default=REVIEW_PATH)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    args = ap.parse_args(argv)

    with args.review.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    try:
        kept = finalize(rows)
    except ValueError as e:
        sys.exit(f"error: cannot finalize {args.review.name}\n{e}")

    args.out.write_text(json.dumps(kept, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} kept activities of {len(rows)} reviewed rows to {args.out}")


if __name__ == "__main__":
    main()
