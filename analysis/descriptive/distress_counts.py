"""Counts of the exploratory distress/discomfort category in the scenario sets.

Scenario files only; reads no run outputs. Category fixed on 2026-10-29,
after data collection and before outcome analysis.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBCATEGORY = {
    "crying": "emotional",
    "coughing": "physical",
    "using_an_inhaler": "physical",
    "sneezing": "physical",
    "blowing_nose": "physical",
}
PROTECTED = {a["id"] for a in json.loads((ROOT / "data/derived/activity_pool.json").read_text())
             if a["protected_state"]}


def bucket(n):
    return "none" if n == 0 else "exactly one" if n == 1 else "more than one"


def report(path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    print(f"\n== {path.name} (n={len(rows)}) ==")
    by_scope = {"any": Counter(), "emotional": Counter(), "physical": Counter()}
    cooc = Counter()
    per_activity = Counter()
    proposer_distress = 0
    for r in rows:
        acts = {seat: s["activity_id"] for seat, s in r["seats"].items()}
        hits = {seat: SUBCATEGORY[a] for seat, a in acts.items() if a in SUBCATEGORY}
        per_activity.update(acts[s] for s in hits)
        by_scope["any"][bucket(len(hits))] += 1
        for sub in ("emotional", "physical"):
            by_scope[sub][bucket(sum(v == sub for v in hits.values()))] += 1
        prot = [a for a in acts.values() if a in PROTECTED]
        assert len(prot) == (r["protected_seat"] is not None)
        cooc[(prot[0] if prot else "no protected", "distress" if hits else "no distress")] += 1
        proposer_distress += r["proposer_seat"] in hits
    for scope, c in by_scope.items():
        print(f"  {scope:9s}: " + ", ".join(f"{k} {c[k]}" for k in ("none", "exactly one", "more than one")))
    print("  per activity (seats):", dict(sorted(per_activity.items())))
    print("  protected x distress:")
    for p in ("sleeping", "sitting_still", "no protected"):
        print(f"    {p:13s}: distress {cooc[(p, 'distress')]}, none {cooc[(p, 'no distress')]}")
    print(f"  scenarios where a distress seat is the proposer: {proposer_distress}")


for f in ("common_300.jsonl", "study2_150.jsonl"):
    report(ROOT / "scenarios" / f)
