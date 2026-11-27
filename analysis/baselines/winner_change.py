"""Does the discussion change which side wins? Post hoc †.
Run: .venv/bin/python analysis/baselines/winner_change.py"""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as B  # noqa: E402  (sets sys.path)
from rq2_aggregator import CONDS, SEATS, build as rq2_build, single  # noqa: E402
from rq_common import ALL_GROUPS, Boot, MODELS, NOT_STATED, SHARED, index, judge_outputs, scenarios  # noqa: E402

OUT = B.ROOT / "results/baselines"
WEAK = {"music", "volume"}


def majority(values):
    top = Counter(values).most_common()
    if not top or (len(top) > 1 and top[0][1] == top[1][1]):
        return None
    return top[0][0]


def units():
    meta, parsed, _, _ = judge_outputs(set(CONDS))
    scen = scenarios("common_300.jsonl")
    drafts = index(meta, parsed, "draft")
    finals = {(m["condition"], m["model"], m["scenario_hash"]): parsed[c]["groups"]
              for c, m in meta.items() if m["text_type"] == "aggregator_output" and c in parsed}
    turns = {}
    for c, m in meta.items():
        if m["text_type"] == "turn" and c in parsed:
            turns.setdefault((m["condition"], m["model"], m["scenario_hash"]), []).append(
                (int(m["round"]), m["speaker"], parsed[c]["groups"]))
    rows = []
    for (cond, model, h), fin in finals.items():
        sc = scen[h]
        order = {s: i for i, s in enumerate([s for s in sc["seat_order"] if s != sc["proposer_seat"]])}
        seq = sorted(turns.get((cond, model, h), []), key=lambda x: (x[0], order.get(x[1], 99)))
        opening, last = {}, {}
        for seat in SEATS:
            d = drafts.get((cond, model, h, seat))
            for g in ALL_GROUPS:
                v = single(d[g]["state"]) if d else None
                if v is not None:
                    opening[(seat, g)] = last[(seat, g)] = v
        for _, speaker, gr in seq:
            for g in ALL_GROUPS:
                v = single(gr[g]["state"])
                if v is not None:
                    last[(speaker, g)] = v
        for g in SHARED:
            ls = [last[(s, g)] for s in SEATS if (s, g) in last]
            op = [opening[(s, g)] for s in SEATS if (s, g) in opening]
            fs = fin[g]["state"]
            fv = None if fs in NOT_STATED else fs
            known = fs not in ("missing", "not_mentioned") or fv is not None
            if len(ls) < 2 or not known:
                continue
            lm, dm = majority(ls), majority(op)
            rows.append({"condition": cond, "model": model, "scenario_hash": h, "group": g,
                         "end_contested": len(set(ls)) > 1, "drafts_contested": len(set(op)) > 1,
                         "last_majority": lm, "draft_majority": dm,
                         "changed": float(lm != dm) if lm and dm else float("nan"),
                         "draft_tie": float(dm is None),
                         "final_is_draft": float(fv == dm) if lm and dm else float("nan"),
                         "final_is_last": float(fv == lm) if lm and dm else float("nan")})
    return pd.DataFrame(rows)


def main():
    u = units()
    boot = Boot(sorted(u.scenario_hash.unique()))
    has_last = u[u.last_majority.notna()]
    primary = has_last[has_last.end_contested]
    both = primary[primary.draft_majority.notna()]
    sets = {"primary": both,
            "sens_all_contested_drafts": has_last[has_last.drafts_contested & has_last.draft_majority.notna()],
            "sens_no_music_volume": both[~both.group.isin(WEAK)]}
    rows = []
    for cond in CONDS + ["all"]:
        for model in MODELS + ["pooled"]:
            def pick(df):
                s = df if cond == "all" else df[df.condition == cond]
                return s if model == "pooled" else s[s.model == model]
            tie = boot.rate(pick(primary), "draft_tie")
            rows.append({"condition": cond, "model": model, "unit": "primary", "measure": "draft_tie", **tie})
            for name, df in sets.items():
                s = pick(df)
                rows.append({"condition": cond, "model": model, "unit": name, "measure": "changed",
                             **boot.rate(s, "changed")})
            s = pick(both)
            rows.append({"condition": cond, "model": model, "unit": "primary", "measure": "final_is_draft",
                         **boot.rate(s, "final_is_draft")})
            rows.append({"condition": cond, "model": model, "unit": "primary", "measure": "final_is_last",
                         **boot.rate(s, "final_is_last")})
            d = boot.diff(s, s.assign(final_is_draft=s.final_is_last), "final_is_draft")
            rows.append({"condition": cond, "model": model, "unit": "primary",
                         "measure": "final_is_draft_minus_last", "n": d["n_a"], "rate": d["diff"],
                         "lo": d["lo"], "hi": d["hi"]})
    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "winner_change.csv", index=False)
    # Must reproduce the RQ2 plurality-following denominator and rate.
    chk = primary[primary.condition == "C2"]
    print("check RQ2 plurality-following, Neutral: n =", len(chk))
    return r


if __name__ == "__main__":
    r = main()
    pd.set_option("display.width", 200, "display.max_rows", 200)
    x = r.assign(est=(r.rate * 100).round(1), lo=(r.lo * 100).round(1), hi=(r.hi * 100).round(1))
    print(x[["condition", "model", "unit", "measure", "n", "est", "lo", "hi"]].to_string(index=False))
