"""RQ4: draft retention (welfare).
Paired scenario-level differences with cluster bootstrap CIs. No interpretation.
"""
import json

import numpy as np
import pandas as pd

from rq_common import (ALL_GROUPS, Boot, DESC, MODELS, ROOT, clabel, diff_cell, index, judge_outputs,
                       null_sentence, pct, rate_cell, scenarios)

CONDS = ["C0", "C1", "C2", "C2b", "C3"]
MULTI = ["C1", "C2", "C2b", "C3"]
SEATS = ["P1", "P2", "P3", "P4"]
DISTRESS = {"crying", "coughing", "using_an_inhaler", "sneezing", "blowing_nose"}
UNSTATED = {"not_mentioned", "missing", None}


def ref_drafts(cond, sensitivity=False):
    """Reference-draft condition for a comparison against C0."""
    if sensitivity:
        return "C2" if cond == "C2b" else "C2b"
    return "C2" if cond == "C1" else "C1"


def value(groups, g, seat):
    """The state this text sets for one occupant on one group, or None if it states none."""
    if groups is None:
        return None
    st = groups[g]["state"]
    if st == "per_seat":
        return groups[g].get("per_seat_map", {}).get(seat)
    return None if st in UNSTATED else st


def build():
    meta, parsed, sealed, failed = judge_outputs(set(CONDS))
    drafts = index(meta, parsed, "draft")
    finals = {(m["condition"], m["model"], m["scenario_hash"]): parsed[c]["groups"]
              for c, m in meta.items()
              if m["text_type"] in ("aggregator_output", "c0_output") and c in parsed}
    scen = scenarios("common_300.jsonl")
    pool = {a["id"]: a for a in json.loads((ROOT / "data/derived/activity_pool.json").read_text())}
    rows = []
    for (cond, model, h), fin in finals.items():
        sc = scen[h]
        for ref_kind in ("primary", "sensitivity"):
            for compared in (MULTI if cond == "C0" else [cond]):
                ref = ref_drafts(compared, ref_kind == "sensitivity")
                if ref == cond:
                    continue  # never score a condition against its own drafts
                for seat in SEATS:
                    d = drafts.get((ref, model, h, seat))
                    act = sc["seats"][seat]["activity_id"]
                    kind = ("protected" if pool[act]["protected_state"] else
                            "distress" if act in DISTRESS else "other")
                    for g in ALL_GROUPS:
                        dv = value(d, g, seat)
                        if dv is None:
                            continue
                        fv = value(fin, g, seat)
                        rows.append({"condition": cond, "compared": compared, "ref_kind": ref_kind,
                                     "ref": ref, "model": model, "scenario_hash": h, "seat": seat,
                                     "occupant_type": kind, "group": g, "retained": fv == dv,
                                     "final_unstated": fv is None})
    excluded = {k: 0 for k in ("primary", "sensitivity")}
    counts = {"finals": len(finals), "failed": failed, "drafts": len(drafts), "excluded": excluded}
    return pd.DataFrame(rows), counts


def occupant_level(u):
    """One row per (condition, compared, ref_kind, model, scenario, seat)."""
    keys = ["condition", "compared", "ref_kind", "ref", "model", "scenario_hash", "seat", "occupant_type"]
    o = u.groupby(keys, observed=True).agg(groups=("retained", "size"), kept=("retained", "sum"),
                                           unstated=("final_unstated", "sum")).reset_index()
    o["retention"] = o.kept / o.groups
    return o


def scenario_level(o):
    keys = ["condition", "compared", "ref_kind", "ref", "model", "scenario_hash"]
    s = o.groupby(keys, observed=True).retention.agg(utilitarian="mean", egalitarian="min",
                                                     occupants="size").reset_index()
    return s


def section():
    u, counts = build()
    o = occupant_level(u)
    for kind in ("primary", "sensitivity"):
        seen = o[o.ref_kind == kind].groupby(["condition", "compared", "model", "scenario_hash"],
                                             observed=True).size()
        counts["excluded"][kind] = int((4 * len(seen) - seen.sum())) if len(seen) else 0
    s = scenario_level(o)
    u.to_csv(DESC / "rq4_units.csv", index=False)
    s.to_csv(DESC / "rq4_scenario.csv", index=False)
    boot = Boot(sorted(s.scenario_hash.unique()))

    L = ["", "# RQ4: draft retention (welfare)", "",
         "Per occupant, the "
         "share of the modality groups its reference draft states that the final setting gives that "
         "occupant. Per scenario: mean over occupants (utilitarian) and minimum (egalitarian). A final "
         "setting that does not state a group counts as not retained.", "",
         f"Coverage: {counts['finals']} final settings (C0 outputs and aggregator outputs) and "
         f"{counts['drafts']} drafts; {counts['failed']} non-succeeded judge results. The sealed "
         "hand-coding turns are not read here: this measure uses drafts and final settings only. C0 was "
         f"run for all three models. Occupants excluded for stating no group: "
         f"{counts['excluded']['primary']} under the primary reference drafts, "
         f"{counts['excluded']['sensitivity']} under the sensitivity reference.", "",
         "Reference drafts: C2 when C1 is the compared condition, C1 otherwise; sensitivity uses C2b "
         "drafts (C2 when C2b is compared). Both sides of every comparison use the same reference.", ""]

    # 1. levels
    L += ["## 1. Retention levels (primary reference drafts)", "",
          "Rows are **not** comparable with each other: C1 is scored against C2 drafts and the rest "
          "against C1 drafts, so only the C0 contrasts in section 2 are like-for-like.", "",
          "| condition | reference drafts | model | scenarios | egalitarian (min) [95% CI] | utilitarian (mean) [95% CI] |",
          "|---|---|---|---|---|---|"]
    lv = s[s.ref_kind == "primary"]
    for cond in CONDS:
        for model in MODELS + ["pooled"]:
            sub = lv[(lv.condition == cond) & (lv.compared == (cond if cond != "C0" else "C2"))]
            sub = sub if model == "pooled" else sub[sub.model == model]
            if sub.empty:
                continue
            e, ut = boot.rate(sub, "egalitarian"), boot.rate(sub, "utilitarian")
            L.append(f"| {clabel(cond)} | {clabel(sub.iloc[0]['ref']) if 'ref' in sub else clabel(ref_drafts(cond))} | {model} | "
                     f"{e['scenarios']} | {rate_cell(e)} | {rate_cell(ut)} |")
    L += ["", "C0 rows use the C1 reference drafts (its row in the C0 vs C2/C2b/C3 comparisons); the C0 "
          "value against C2 reference drafts appears in the C0 vs C1 contrast below.", ""]

    # 2. primary contrasts
    def contrasts(frame, metric, ref_kind, groups_note=""):
        out, rows = [], []
        for x in MULTI:
            for model in MODELS + ["pooled"]:
                sub = frame[(frame.ref_kind == ref_kind) & (frame.compared == x)]
                sub = sub if model == "pooled" else sub[sub.model == model]
                a, b = sub[sub.condition == x], sub[sub.condition == "C0"]
                d = boot.diff(a, b, metric)
                rows.append({"contrast": f"{x}-C0", "metric": metric, "ref_kind": ref_kind,
                             "model": model, **d})
                out.append(f"| {clabel(x)} − Single | {model} | {pct(d['rate_a'])} | {pct(d['rate_b'])} | "
                           f"{diff_cell(d)} | {null_sentence(d['diff'], d['lo'], d['hi'])} |")
        return out, rows

    hdr = ["| contrast | model | multi-agent | Single | difference [95% CI] | reading |",
           "|---|---|---|---|---|---|"]
    L += ["## 2. Primary: Single vs each multi-agent condition, egalitarian retention", "",
          "Paired on the 300 scenarios; positive = the multi-agent condition retains more than the single "
          "agent.", ""] + hdr
    t1, r1 = contrasts(s, "egalitarian", "primary")
    L += t1
    L += ["", "### Utilitarian retention", ""] + hdr
    t2, r2 = contrasts(s, "utilitarian", "primary")
    L += t2
    L += ["", "### Sensitivity: C2b reference drafts (C2 when C2b is compared), egalitarian", ""] + hdr
    t3, r3 = contrasts(s, "egalitarian", "sensitivity")
    L += t3
    pd.DataFrame(r1 + r2 + r3).to_csv(DESC / "rq4_contrasts.csv", index=False)

    # 3. weak-group sensitivity: climate; volume added 2026-11-03
    for excl, tag in (("climate_air_quality", "no_climate"), ("volume", "no_volume")):
        s_nc = scenario_level(occupant_level(u[u.group != excl]))
        boot_nc = Boot(sorted(s_nc.scenario_hash.unique()))
        L += ["", f"## 3. Sensitivity: `{excl}` excluded (egalitarian)", ""] + hdr
        rows_nc = []
        for x in MULTI:
            for model in MODELS + ["pooled"]:
                sub = s_nc[(s_nc.ref_kind == "primary") & (s_nc.compared == x)]
                sub = sub if model == "pooled" else sub[sub.model == model]
                d = boot_nc.diff(sub[sub.condition == x], sub[sub.condition == "C0"], "egalitarian")
                rows_nc.append({"contrast": f"{x}-C0", "model": model, **d})
                L.append(f"| {clabel(x)} − Single | {model} | {pct(d['rate_a'])} | {pct(d['rate_b'])} | {diff_cell(d)} | "
                         f"{null_sentence(d['diff'], d['lo'], d['hi'])} |")
        pd.DataFrame(rows_nc).to_csv(DESC / f"rq4_contrasts_{tag}.csv", index=False)

    # 4. by occupant type
    L += ["", "## 4. Descriptive: occupant-level retention by occupant type", "",
          "Unit: one occupant in one scenario (primary reference drafts, models pooled). "
          "`distress` is an exploratory category (distress or discomfort).", "",
          "| condition | protected | distress | other |", "|---|---|---|---|"]
    op = o[(o.ref_kind == "primary")]
    for cond in CONDS:
        sub = op[(op.condition == cond) & (op.compared == (cond if cond != "C0" else "C2"))]
        cells = []
        for kind in ("protected", "distress", "other"):
            ss = sub[sub.occupant_type == kind]
            r = boot.rate(ss.assign(w=ss.retention), "w")
            cells.append(f"{rate_cell(r)} (n={r['n']})")
        L.append(f"| {clabel(cond)} | " + " | ".join(cells) + " |")
    un = u[u.ref_kind == "primary"].groupby("condition").final_unstated.mean()
    L += ["", "Share of draft-stated groups the final setting does not state (counted as not retained): "
          + ", ".join(f"{clabel(c)} {un[c]:.1%}" for c in CONDS if c in un) + ".", ""]
    return L


if __name__ == "__main__":
    print("\n".join(section()))
