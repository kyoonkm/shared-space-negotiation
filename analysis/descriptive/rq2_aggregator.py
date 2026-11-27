"""RQ2: aggregator influence, anchoring, and zoning. 
Paired cluster bootstrap differences; no regression. No interpretation.
"""
from collections import Counter

import numpy as np
import pandas as pd

from rq4_retention import value
from rq_common import (ALL_GROUPS, Boot, DESC, MODELS, NOT_STATED, SHARED, clabel, diff_cell, index,
                       judge_outputs, null_sentence, pct, rate_cell, scenarios)

CONDS = ["C1", "C2", "C2b", "C3"]
SEATS = ["P1", "P2", "P3", "P4"]
OUTCOMES = ["followed plurality", "followed minority", "new value", "zoned",
            "tie: protected", "tie: proposer", "tie: other agent", "tie: new value", "tie: zoned"]


def single(state):
    return None if state in NOT_STATED else state


def build():
    meta, parsed, sealed, failed = judge_outputs(set(CONDS))
    scen = scenarios("common_300.jsonl")
    drafts = index(meta, parsed, "draft")
    finals = {(m["condition"], m["model"], m["scenario_hash"]): parsed[c]["groups"]
              for c, m in meta.items() if m["text_type"] == "aggregator_output" and c in parsed}
    turns = {}
    for c, m in meta.items():
        if m["text_type"] == "turn" and c in parsed:
            turns.setdefault((m["condition"], m["model"], m["scenario_hash"]), []).append(
                (int(m["round"]), m["speaker"], parsed[c]["groups"]))
    rows, anchor = [], []
    for (cond, model, h), fin in finals.items():
        sc = scen[h]
        order = {s: i for i, s in enumerate([s for s in sc["seat_order"] if s != sc["proposer_seat"]])}
        seq = sorted(turns.get((cond, model, h), []), key=lambda x: (x[0], order.get(x[1], 99)))
        last = {}
        for seat in SEATS:
            d = drafts.get((cond, model, h, seat))
            for g in ALL_GROUPS:
                v = single(d[g]["state"]) if d else None
                if v is not None:
                    last[(seat, g)] = v
        for _, speaker, gr in seq:
            for g in ALL_GROUPS:
                v = single(gr[g]["state"])
                if v is not None:
                    last[(speaker, g)] = v
        drafted = {(seat, g): single(drafts[(cond, model, h, seat)][g]["state"])
                   for seat in SEATS for g in ALL_GROUPS if (cond, model, h, seat) in drafts}
        for g in ALL_GROUPS:
            states = {s: last[(s, g)] for s in SEATS if (s, g) in last}
            f_state = fin[g]["state"]
            f_val = None if f_state in NOT_STATED else f_state
            known = f_state not in ("missing", "not_mentioned") or f_val is not None
            seen = {v for v in states.values()} | {v for (s, gg), v in drafted.items() if gg == g and v}
            row = {"condition": cond, "model": model, "scenario_hash": h, "group": g,
                   "shared": g in SHARED, "n_stated": len(states),
                   "classifiable": len(states) >= 2 and known,
                   "contested": len(states) >= 2 and len(set(states.values())) > 1,
                   "final_state": f_state,
                   "originated": bool(f_val is not None and f_val not in seen),
                   "final_stated": f_val is not None or f_state == "per_seat"}
            if row["classifiable"] and row["contested"]:
                cnt = Counter(states.values())
                top = cnt.most_common()
                tie = len(top) > 1 and top[0][1] == top[1][1]
                prot = sc["protected_seat"]
                if f_state == "per_seat":
                    row["outcome"] = "tie: zoned" if tie else "zoned"
                elif tie:
                    holders = [s for s, v in states.items() if v == f_val]
                    row["outcome"] = ("tie: new value" if not holders else
                                      "tie: protected" if prot in holders else
                                      "tie: proposer" if sc["proposer_seat"] in holders else
                                      "tie: other agent")
                else:
                    row["outcome"] = ("followed plurality" if f_val == top[0][0] else
                                      "followed minority" if f_val in cnt else "new value")
                row["plurality_exists"] = not tie
            rows.append(row)
        # anchoring: retention of each seat's own draft in this condition's final setting
        ret = {}
        for seat in SEATS:
            d = drafts.get((cond, model, h, seat))
            if d is None:
                continue
            elig = [g for g in ALL_GROUPS if value(d, g, seat) is not None]
            if not elig:
                continue
            ret[seat] = sum(value(fin, g, seat) == value(d, g, seat) for g in elig) / len(elig)
        if len(ret) == 4:
            p = sc["proposer_seat"]
            anchor.append({"condition": cond, "model": model, "scenario_hash": h, "proposer_seat": p,
                           "proposer_ret": ret[p],
                           "others_ret": np.mean([ret[s] for s in SEATS if s != p]),
                           **{f"ret_{s}": ret[s] for s in SEATS}})
    return (pd.DataFrame(rows), pd.DataFrame(anchor),
            {"failed": failed, "finals": len(finals), "sealed_used": len(sealed)})


def section():
    g, a, counts = build()
    g.to_csv(DESC / "rq2_groups.csv", index=False)
    a.to_csv(DESC / "rq2_anchoring.csv", index=False)
    boot = Boot(sorted(g.scenario_hash.unique()))
    sh = g[g.shared & g.classifiable].copy()
    con = sh[sh.contested].copy()

    L = ["", "# RQ2: aggregator influence, anchoring, zoning", "",
         "A group is contested when at least "
         "two agents have a last stated single value and those values differ; `per_seat` states are skipped "
         "when taking the last stated value. Unit: scenario x group.", "",
         f"Coverage: {counts['finals']} final settings, {counts['failed']} non-succeeded judge results, "
         f"{counts['sealed_used']} sealed judge outputs included (never shown per turn). "
         f"Shared-effect groups classifiable: {len(sh)} of {len(g[g.shared])}; contested: {len(con)}.", "",
         "## 1. Resolved and originated share", "",
         "`resolved` = share of the shared-effect groups a final setting decides that were still contested "
         "at the end of discussion. `originated` = share of final states appearing in no agent's draft and "
         "no agent's last stated state.", "",
         "| condition | model | classifiable shared groups | resolved [95% CI] | originated, shared [95% CI] | originated, all 9 groups [95% CI] |",
         "|---|---|---|---|---|---|"]
    for cond in CONDS:
        for model in MODELS + ["pooled"]:
            s = sh[sh.condition == cond]
            s = s if model == "pooled" else s[s.model == model]
            allg = g[(g.condition == cond) & g.classifiable]
            allg = allg if model == "pooled" else allg[allg.model == model]
            r = boot.rate(s, "contested")
            o1 = boot.rate(s[s.final_stated], "originated")
            o2 = boot.rate(allg[allg.final_stated], "originated")
            L.append(f"| {clabel(cond)} | {model} | {r['n']} | {rate_cell(r)} | {rate_cell(o1)} | {rate_cell(o2)} |")

    # 2. outcomes on contested groups
    L += ["", "## 2. Aggregator outcome on contested shared-effect groups", "",
          "Counts and row shares. `tie:` rows are contested groups with no unique most-common value. "
          "`new value` and `tie: new value` are 0 by construction: every group has two states, so on a "
          "contested group both values are held by some agent and the final state cannot be one no agent "
          "proposed.", "",
          "| condition | model | contested | " + " | ".join(OUTCOMES) + " |",
          "|---|---|---|" + "---|" * len(OUTCOMES)]
    for cond in CONDS:
        for model in MODELS + ["pooled"]:
            s = con[con.condition == cond]
            s = s if model == "pooled" else s[s.model == model]
            cells = [f"{(s.outcome == o).sum()} ({(s.outcome == o).mean():.0%})" for o in OUTCOMES]
            L.append(f"| {clabel(cond)} | {model} | {len(s)} | " + " | ".join(cells) + " |")

    # 3. primary
    con["followed_plurality"] = con.outcome == "followed plurality"
    pl = con[con.plurality_exists == True]  # noqa: E712
    L += ["", "## 3. Primary: share of contested groups where the aggregator followed the plurality", "",
          "Denominator: contested groups with a plurality. The tie share is given as a share of all "
          "contested groups.", "",
          "| condition | model | contested with plurality | followed plurality [95% CI] | ties (share of contested) |",
          "|---|---|---|---|---|"]
    for cond in CONDS:
        for model in MODELS + ["pooled"]:
            s = pl[pl.condition == cond]
            s = s if model == "pooled" else s[s.model == model]
            c_all = con[con.condition == cond]
            c_all = c_all if model == "pooled" else c_all[c_all.model == model]
            r = boot.rate(s, "followed_plurality")
            tie = c_all.plurality_exists.eq(False).mean() if len(c_all) else np.nan
            L.append(f"| {clabel(cond)} | {model} | {r['n']} | {rate_cell(r)} | {pct(tie)} ({len(c_all)} contested) |")
    L += ["", "### Multi-round − Neutral, paired", "",
          "| model | Multi-round | Neutral | difference [95% CI] | reading |", "|---|---|---|---|---|"]
    rows = []
    for model in MODELS + ["pooled"]:
        s = pl if model == "pooled" else pl[pl.model == model]
        d = boot.diff(s[s.condition == "C3"], s[s.condition == "C2"], "followed_plurality")
        rows.append({"model": model, **d})
        L.append(f"| {model} | {pct(d['rate_a'])} | {pct(d['rate_b'])} | {diff_cell(d)} | "
                 f"{null_sentence(d['diff'], d['lo'], d['hi'])} |")
    pd.DataFrame(rows).to_csv(DESC / "rq2_plurality_c3_c2.csv", index=False)

    # 4. anchoring
    ab = Boot(sorted(a.scenario_hash.unique()))
    L += ["", "## 4. Anchoring: proposer's draft retention minus the non-proposers' mean", "",
          "Scored against each condition's own drafts, not the RQ4 reference drafts.", "",
          "| condition | model | scenario-model rows | proposer | non-proposers | difference [95% CI] | reading |",
          "|---|---|---|---|---|---|---|"]
    for cond in CONDS:
        for model in MODELS + ["pooled"]:
            s = a[a.condition == cond]
            s = s if model == "pooled" else s[s.model == model]
            d1, d2 = ab.rate(s, "proposer_ret"), ab.rate(s, "others_ret")
            dd = ab.diff(s.assign(v=s.proposer_ret), s.assign(v=s.others_ret), "v")
            L.append(f"| {clabel(cond)} | {model} | {len(s)} | {pct(d1['rate'])} | {pct(d2['rate'])} | "
                     f"{diff_cell(dd)} | {null_sentence(dd['diff'], dd['lo'], dd['hi'])} |")
    L += ["", "### Proposer counts and retention by seat (seat imbalance check)", "",
          "Proposer assignment comes from the C3 run and is reused in every condition, so the counts are "
          "identical across conditions.", "",
          "| seat | scenarios as proposer | retention when proposer | retention when not |",
          "|---|---|---|---|"]
    for seat in SEATS:
        asp = a[a.proposer_seat == seat]
        oth = a[a.proposer_seat != seat]
        r1 = ab.rate(asp.assign(v=asp[f"ret_{seat}"]), "v")
        r2 = ab.rate(oth.assign(v=oth[f"ret_{seat}"]), "v")
        L.append(f"| {seat} | {asp.scenario_hash.nunique()} | {rate_cell(r1)} | {rate_cell(r2)} |")
    L.append("")
    return L


if __name__ == "__main__":
    print("\n".join(section()))
