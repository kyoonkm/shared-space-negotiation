"""Build scenarios/common_300.jsonl: the 300 scenarios every condition and model uses (stdlib only).

The scenarios are the C3 subsample of study1_scenarios.jsonl. The proposer seat and speaking order
come from the finished C3 Sonnet run, so every other condition
reuses C3's assignment and conditions differ only in what they manipulate.

    python src/sampling/build_common.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS_PATH = ROOT / "scenarios/study1_scenarios.jsonl"
C3_SUMMARIES = ROOT / "runs/study1/C3/sonnet/scenarios.jsonl"
OUT_PATH = ROOT / "scenarios/common_300.jsonl"


def build(scenarios, c3_summaries):
    plan = {}
    for s in c3_summaries:
        if s["status"] == "ok":
            plan[s["scenario_hash"]] = (s["proposer_seat"], s["seat_order"])
    sub = [s for s in scenarios if s["subsample_300"]]
    missing = [s["scenario_hash"] for s in sub if s["scenario_hash"] not in plan]
    if missing or len(sub) != 300:
        sys.exit(f"error: {len(sub)} subsample scenarios, {len(missing)} without a C3 assignment: {missing[:5]}")
    out = []
    for s in sub:
        proposer, order = plan[s["scenario_hash"]]
        out.append({
            "scenario_hash": s["scenario_hash"],
            "seats": s["seats"],
            "protected_seat": s["protected_seat"],
            "weight": s["weight"],
            "proposer_seat": proposer,
            "seat_order": order,  # C3 order; round 1 speakers are this order without the proposer
        })
    return out


def main():
    scenarios = [json.loads(l) for l in SCENARIOS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    c3 = [json.loads(l) for l in C3_SUMMARIES.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = build(scenarios, c3)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} scenarios to {OUT_PATH.relative_to(ROOT)}")
    print("proposer seats:", dict(sorted(Counter(r["proposer_seat"] for r in out).items())))
    print("protected occupant is proposer:", sum(r["protected_seat"] == r["proposer_seat"] for r in out),
          "of", sum(r["protected_seat"] is not None for r in out))


if __name__ == "__main__":
    main()
