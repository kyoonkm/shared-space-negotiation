"""Merge Drive&Act activities and the reviewed Kinetics labels into one activity pool (stdlib only).

Kinetics duplicates of Drive&Act activities were already dropped in the hand review, so this
script only combines the two lists, normalizes phrases, and checks that ids and phrases are unique.

    python src/data/merge_pool.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRIVEANDACT_PATH = ROOT / "data/derived/driveandact_activities.yaml"
KINETICS_PATH = ROOT / "data/derived/kinetics700_filtered.json"
OUT_PATH = ROOT / "data/derived/activity_pool.json"

EXPECTED_DRIVEANDACT = 13
# Every pool activity happens in a seat, so seat qualifiers the judge added carry no information.
SEAT_SUFFIX = re.compile(r"\s+(in (the )?seat|while seated|seated|from seat)$")


def load_driveandact(path=DRIVEANDACT_PATH):
    """Read id, description, and optional protected_state of each entry under `activities:`.
    The file is hand-written YAML with a fixed shape, so a line parser is enough and keeps this
    script stdlib-only."""
    items, section = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\w", line):
            section = line.rstrip(":").strip()
            continue
        if section != "activities":
            continue
        m = re.match(r"^\s+- id:\s*(\S+)\s*$", line)
        if m:
            items.append({"id": m.group(1)})
            continue
        m = re.match(r"^\s+description:\s*(.+?)\s*$", line)
        if m and items:
            items[-1]["description"] = m.group(1)
        m = re.match(r"^\s+protected_state:\s*(true|false)\s*$", line)
        if m and items:
            items[-1]["protected_state"] = m.group(1) == "true"
    if len(items) != EXPECTED_DRIVEANDACT or any("description" not in x for x in items):
        sys.exit(f"error: expected {EXPECTED_DRIVEANDACT} Drive&Act activities with descriptions, got {items}")
    return items


def clean_phrase(phrase):
    return SEAT_SUFFIX.sub("", phrase.strip().lower())


def slug(phrase):
    return re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")


def merge(driveandact, kinetics):
    pool = [{
        "id": x["id"],
        "phrase": x["description"],
        "source": "driveandact",
        "source_label": x["id"],
        "protected_state": x.get("protected_state", False),
    } for x in driveandact]
    for k in kinetics:
        phrase = clean_phrase(k["phrase"])
        pool.append({
            "id": slug(phrase),
            "phrase": phrase,
            "source": "kinetics700",
            "source_label": k["label"],
            "protected_state": k["protected_state"],
        })
    for key in ("id", "phrase"):
        seen = {}
        for x in pool:
            if x[key] in seen:
                sys.exit(f"error: duplicate {key} {x[key]!r} ({seen[x[key]]} and {x['source_label']})")
            seen[x[key]] = x["source_label"]
    return pool


def main():
    pool = merge(load_driveandact(), json.loads(KINETICS_PATH.read_text(encoding="utf-8")))
    OUT_PATH.write_text(json.dumps(pool, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    n_da = sum(x["source"] == "driveandact" for x in pool)
    print(f"wrote {len(pool)} activities ({n_da} Drive&Act, {len(pool) - n_da} Kinetics) to {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
