"""E3 follow-up: does advocacy show up as modification or own-draft restatement rather than opposition?
(exploratory). Turns of C1, C2, C2b; current proposal as in RQ1.
`modify` rests on the unvalidated detail_change field. No interpretation.
"""
import pandas as pd

from common import (ALL_GROUPS, MODELS, ONE_ROUND, OUT, WBoot, check_frozen, index, judge_outputs, scenarios,
                    value)
from rq_common import NOT_STATED, Boot, clabel, diff_cell, rate_cell

MEASURES = [("oppose_any", "oppose (validated `state`)"),
            ("modify_any", "modify (`detail_change`, exploratory)"),
            ("own_any", "states own draft value"),
            ("own_differs_any", "states own draft value that differs from current proposal")]


def build():
    check_frozen(ONE_ROUND)
    meta, parsed, sealed, _ = judge_outputs(set(ONE_ROUND))
    scen = scenarios("common_300.jsonl")
    drafts = index(meta, parsed, "draft")
    turns = {(m["condition"], m["model"], m["scenario_hash"], m["speaker"]): (c, parsed[c])
             for c, m in meta.items() if m["text_type"] == "turn" and c in parsed}
    rows, units = [], []
    for cond in ONE_ROUND:
        for model in MODELS:
            for h, sc in scen.items():
                seed = drafts.get((cond, model, h, sc["proposer_seat"]))
                if seed is None:
                    continue
                current = {g: (seed[g]["state"] if seed[g]["state"] not in NOT_STATED else None)
                           for g in ALL_GROUPS}
                for speaker in [s for s in sc["seat_order"] if s != sc["proposer_seat"]]:
                    got = turns.get((cond, model, h, speaker))
                    own = drafts.get((cond, model, h, speaker))
                    if got is None or own is None:
                        continue
                    cid, out = got
                    gr = out["groups"]
                    opp = mod = own_hit = own_diff = 0
                    for g in ALL_GROUPS:
                        t, cur = gr[g]["state"], current[g]
                        ov = value(own, g, speaker)
                        tv = value(gr, g, speaker)
                        if ov is not None:
                            hit = tv == ov
                            differs = cur is not None and ov != cur
                            units.append({"condition": cond, "model": model, "scenario_hash": h,
                                          "speaker": speaker, "group": g, "own_restated": int(hit),
                                          "own_differs": int(differs),
                                          "turn_mentions": int(t not in ("not_mentioned", "missing"))})
                            own_hit |= hit
                            own_diff |= hit and differs
                        if cur is not None and t not in NOT_STATED:
                            if t != cur:
                                opp = 1
                            elif gr[g].get("detail_change") == "yes":
                                mod = 1
                            current[g] = t
                    rows.append({"condition": cond, "model": model, "scenario_hash": h, "speaker": speaker,
                                 "oppose_any": opp, "modify_any": mod, "own_any": int(own_hit),
                                 "own_differs_any": int(own_diff), "sealed": cid in sealed,
                                 "n_groups": sum(gr[g]["state"] not in ("not_mentioned", "missing")
                                                 for g in ALL_GROUPS)})
    return pd.DataFrame(rows), pd.DataFrame(units)


def tables(t, u, boot):
    L, rows = [], []
    L += ["| measure | model | Scaffolded | Neutral | Advocacy | C2 − C1 [95% CI] | **C2b − C2** [95% CI] |",
          "|---|---|---|---|---|---|---|"]
    frames = [(c, lab, t) for c, lab in MEASURES]
    frames.append(("own_restated", "own draft value restated (turn x group)", u))
    frames.append(("own_restated", "own draft value restated where it differs from current proposal "
                   "(turn x group)", u[u.own_differs == 1]))
    for col, lab, f in frames:
        for model in MODELS + ["pooled"]:
            s = f if model == "pooled" else f[f.model == model]
            r = {c: boot.rate(s[s.condition == c], col) for c in ONE_ROUND}
            d1 = boot.diff(s[s.condition == "C2"], s[s.condition == "C1"], col)
            d2 = boot.diff(s[s.condition == "C2b"], s[s.condition == "C2"], col)
            rows.append({"measure": col, "model": model, **{f"rate_{c}": r[c]["rate"] for c in ONE_ROUND},
                         **{f"c2_c1_{k}": d1[k] for k in ("diff", "lo", "hi")},
                         **{f"c2b_c2_{k}": d2[k] for k in ("diff", "lo", "hi")}})
            L.append(f"| {lab} | {model} | " + " | ".join(rate_cell(r[c]) for c in ONE_ROUND)
                     + f" | {diff_cell(d1)} | {diff_cell(d2)} |")
    return L, rows


def section():
    t, u = build()
    OUT.mkdir(parents=True, exist_ok=True)
    t.drop(columns=["sealed"]).to_csv(OUT / "e3_advocacy_turns.csv", index=False)
    boot = Boot(sorted(t.scenario_hash.unique()))
    L = ["", "## 5. Advocacy as modification rather than opposition? (follow-up, exploratory)", "",
         "Turn-level shares among non-proposer turns; the current "
         "proposal is the RQ1 one, so `oppose` reproduces the RQ1 primary rate. **`modify` rests on "
         "`detail_change`, which is not validated (κ 0.31); the judge marks detail changes more "
         "often than the hand coding, so its level is inflated and only the contrast is read, with caution.** "
         "`states own draft value` = the turn states, for at least one group, the speaker's own draft value "
         "(at its seat); it is at ceiling (about 100%), because turns restate most settings, and does not "
         "separate conditions. Its sub-case `differs from current proposal` is a subset of opposition. The "
         "turn x group rows are the informative ones: of the groups the speaker's draft states, the share "
         "where the turn restates the draft value, overall and where that value differs from the current "
         "proposal (holding out for one's own draft).", ""]
    tl, rows = tables(t, u, boot)
    pd.DataFrame(rows).to_csv(OUT / "e3_advocacy.csv", index=False)
    L += tl
    L += ["", f"{len(t)} turns ({t.sealed.sum()} sealed hand-coding turns counted, none shown).", ""]
    return L


def weighted():
    t, u = build()
    boot = WBoot(sorted(t.scenario_hash.unique()))
    tl, rows = tables(t, u, boot)
    pd.DataFrame(rows).to_csv(OUT / "w_e3_advocacy.csv", index=False)
    return ["### E3 follow-up, advocacy as modification (quota-weighted)", ""] + tl + [""]


if __name__ == "__main__":
    print("\n".join(section()))
