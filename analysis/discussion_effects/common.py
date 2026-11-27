"""Shared loading for the exploratory E1-E3 analyses. Read-only on runs/; no
model calls. Reuses analysis/descriptive (rq_common, rq4_retention) and refuses any condition whose study
has no FROZEN marker.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/descriptive"))

from rq4_retention import DISTRESS, SEATS, value  # noqa: E402,F401
from rq_common import ALL_GROUPS, GROUPS, MODELS, SHARED, Boot, index, judge_outputs, scenarios  # noqa: E402,F401

OUT = ROOT / "analysis/outputs/discussion_effects"
MULTI = ["C1", "C2", "C2b", "C3"]
ONE_ROUND = ["C1", "C2", "C2b"]
WEIGHTS = {h: r["weight"] for h, r in scenarios("common_300.jsonl").items()}


class WBoot(Boot):
    """Quota-weighted Boot: each scenario's numerator and denominator are multiplied by
    its `weight`, so rates are weighted ratios of sums. Same draw as Boot for the same hashes and seed."""

    def __init__(self, hashes, **kw):
        super().__init__(hashes, **kw)
        self.w = np.array([WEIGHTS[h] for h in self.hashes], float)

    def arrays(self, sub, num_col, den_mask=None):
        num, den = super().arrays(sub, num_col, den_mask)
        return num * self.w, den * self.w


def study_of(condition):
    if condition == "C0s":  # Single-structured, frozen on its own
        return "robustness"
    return "study2" if condition.startswith("S2-") else "study1"


def check_frozen(conditions):
    """Fail unless every condition's study has runs/<study>/FROZEN."""
    for study in sorted({study_of(c) for c in conditions}):
        marker = ROOT / "runs" / study / "FROZEN"
        if not marker.exists():
            raise SystemExit(f"{study} has no FROZEN marker ({marker}); its runs are not read.")


def load(conditions):
    """Drafts, final settings, ordered turns, scenarios, and occupant kinds for the given conditions."""
    check_frozen(conditions)
    meta, parsed, sealed, failed = judge_outputs(set(conditions))
    drafts = index(meta, parsed, "draft")
    finals = {(m["condition"], m["model"], m["scenario_hash"]): parsed[c]["groups"]
              for c, m in meta.items()
              if m["text_type"] in ("aggregator_output", "c0_output") and c in parsed}
    scen = scenarios("common_300.jsonl")
    raw = {}
    for c, m in meta.items():
        if m["text_type"] == "turn" and c in parsed:
            raw.setdefault((m["condition"], m["model"], m["scenario_hash"]), []).append(
                (int(m["round"]), m["speaker"], parsed[c]["groups"]))
    turns = {}
    for key, seq in raw.items():
        sc = scen[key[2]]
        order = {s: i for i, s in enumerate([s for s in sc["seat_order"] if s != sc["proposer_seat"]])}
        turns[key] = sorted(seq, key=lambda x: (x[0], order.get(x[1], 99)))
    pool = {a["id"]: a for a in json.loads((ROOT / "data/derived/activity_pool.json").read_text())}

    def kind(h, seat):
        act = scen[h]["seats"][seat]["activity_id"]
        return ("protected" if pool[act]["protected_state"] else
                "distress" if act in DISTRESS else "other")

    sealed_scen = {(meta[c]["condition"], meta[c]["model"], meta[c]["scenario_hash"]) for c in sealed}
    return {"drafts": drafts, "finals": finals, "turns": turns, "scen": scen, "kind": kind,
            "failed": failed, "n_sealed": len(sealed), "sealed_scen": sealed_scen}


def retention(setting, ref, seat):
    """RQ4 retention of one occupant's reference draft in a setting, or None if the draft states no
    group. `setting` may itself be a draft (E1 W_pre)."""
    elig = [g for g in ALL_GROUPS if value(ref, g, seat) is not None]
    if not elig:
        return None
    return sum(value(setting, g, seat) == value(ref, g, seat) for g in elig) / len(elig)


def welfare(setting, refs):
    """(utilitarian, egalitarian, {seat: retention}) over occupants whose reference draft states a group."""
    per = {s: r for s in SEATS if refs.get(s) is not None
           for r in [retention(setting, refs[s], s)] if r is not None}
    if not per:
        return None, None, per
    return sum(per.values()) / len(per), min(per.values()), per
