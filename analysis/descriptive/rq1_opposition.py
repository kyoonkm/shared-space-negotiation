"""RQ1: opposition rate across C1 (scaffolded), C2 (neutral), and C2b (advocacy).
No interpretation is written here.

Current proposal per group = most recent stated state in the discussion so far, seeded by the proposer's
draft. Proposer seed drafts are not turns. Oppose = the turn states a value for a group that differs from
the current proposal; per_seat and missing are excluded and do not update the current proposal.
"""
import re

import numpy as np
import pandas as pd

from rq_common import (ALL_GROUPS, SHARED, Boot, DESC, MODELS, NOT_STATED, clabel, diff_cell, flag, index, judge_outputs,
                       null_sentence, pct, rate_cell, scenarios)

CONDS = ["C1", "C2", "C2b"]
MARKER = re.compile(r"\[?\bI\s+(AGREE|DISAGREE)\b\]?", re.IGNORECASE)


def build():
    """(turn-level frame, unit-level frame, coverage counts)."""
    meta, parsed, sealed, failed = judge_outputs(set(CONDS))
    scen = scenarios("common_300.jsonl")
    drafts = index(meta, parsed, "draft")
    turns = {}
    for c, m in meta.items():
        if m["text_type"] == "turn" and c in parsed:
            turns[(m["condition"], m["model"], m["scenario_hash"], m["speaker"])] = (c, parsed[c])
    trows, urows, per_seat_seen, missing_order = [], [], 0, 0
    for cond in CONDS:
        for model in MODELS:
            for h, sc in scen.items():
                seed = drafts.get((cond, model, h, sc["proposer_seat"]))
                if seed is None:
                    continue
                current = {g: (seed[g]["state"] if seed[g]["state"] not in NOT_STATED else None)
                           for g in ALL_GROUPS}
                order = [s for s in sc["seat_order"] if s != sc["proposer_seat"]]
                for pos, speaker in enumerate(order, start=1):
                    got = turns.get((cond, model, h, speaker))
                    if got is None:
                        missing_order += 1
                        continue
                    cid, out = got
                    opposed = []
                    for g in ALL_GROUPS:
                        t, cur = out["groups"][g]["state"], current[g]
                        if t == "per_seat":
                            per_seat_seen += 1
                        eligible = cur is not None and t not in NOT_STATED
                        if cur is not None:
                            urows.append({"condition": cond, "model": model, "scenario_hash": h,
                                          "turn_id": cid, "group": g, "mentioned": t not in NOT_STATED,
                                          "oppose": bool(eligible and t != cur)})
                        if eligible:
                            if t != cur:
                                opposed.append(g)
                            current[g] = t
                    endorses = out.get("endorses_whole_current_proposal", "").lower() == "yes"
                    trows.append({"condition": cond, "model": model, "scenario_hash": h, "turn_id": cid,
                                  "position": pos, "speaker": speaker,
                                  "opposed_groups": ",".join(opposed), "n_opposed": len(opposed),
                                  "oppose_any": bool(opposed), "endorses_whole": endorses,
                                  "neither": not opposed and not endorses,
                                  "sealed": cid in sealed})
    t = pd.DataFrame(trows)
    u = pd.DataFrame(urows)
    counts = {"turns_judged": sum(1 for _, m in meta.items() if m["text_type"] == "turn"),
              "turns_used": len(t), "turns_missing": missing_order, "failed": failed,
              "sealed_used": len(sealed), "per_seat_states": per_seat_seen}
    return t, u, counts


def oppose_any(t, groups):
    """Recompute turn-level opposition on a restricted group set (sensitivity)."""
    keep = set(groups)
    return t.opposed_groups.map(lambda s: bool(keep & set(x for x in s.split(",") if x)))


def markers(scen_hashes):
    """C1 only: explicit template markers in the raw turn text, against the judge-based opposition."""
    from loader import load
    calls = load()
    d = calls[(calls.condition == "C1") & (calls.stage == "turn")].copy()
    d["marker"] = d.response_text.map(
        lambda x: (m.group(1).upper() if (m := MARKER.search(x or "")) else "none"))
    d = d[d.scenario_hash.isin(scen_hashes)]
    return d[["condition", "model_key", "scenario_hash", "speaker", "marker"]].rename(
        columns={"model_key": "model"})


def section():
    t, u, counts = build()
    t.to_csv(DESC / "rq1_turns.csv", index=False)
    u.to_csv(DESC / "rq1_units.csv", index=False)
    boot = Boot(sorted(t.scenario_hash.unique()))
    L = ["", "# RQ1: opposition across Scaffolded, Neutral and Advocacy", "",
         "Opposition is computed in code from the "
         "validated judge `state` field; the current proposal is the most recent stated state in the "
         "discussion so far, seeded by the proposer's draft. Proposer seed drafts are not counted as turns.",
         "", f"Coverage: {counts['turns_used']} turns used of {counts['turns_judged']} judged, "
         f"{counts['turns_missing']} expected turns absent, {counts['failed']} non-succeeded judge results, "
         f"{counts['sealed_used']} sealed judge outputs included (never shown per turn). "
         f"{counts['per_seat_states']} turn-group states were `per_seat`; these are excluded and do not "
         "update the current proposal.", ""]

    # --- rates per condition x model, and pooled
    L += ["## 1. Rates per condition and model", "",
          "`oppose (turn)` = share of turns opposing at least one group. `oppose (turn x group)` = share of "
          "turn-group units that oppose, among units where the group was stated in the turn and a current "
          "proposal existed. `endorses whole` is the judge's yes/no field (kappa 1.00 on the 31 hand-coded turns, 0.55 "
          "[-0.02, 1.00] on 90). `neither` = neither opposes nor endorses the whole proposal.", "",
          "| condition | model | turns | oppose (turn) | units | oppose (turn x group) | endorses whole | neither |",
          "|---|---|---|---|---|---|---|---|"]
    rows = []
    for cond in CONDS:
        for model in MODELS + ["pooled"]:
            ts = t[t.condition == cond] if model == "pooled" else t[(t.condition == cond) & (t.model == model)]
            us = u[u.condition == cond] if model == "pooled" else u[(u.condition == cond) & (u.model == model)]
            r_any = boot.rate(ts, "oppose_any")
            r_unit = boot.rate(us[us.mentioned], "oppose")
            r_end = boot.rate(ts, "endorses_whole")
            r_nei = boot.rate(ts, "neither")
            rows.append(dict(condition=cond, model=model, turns=r_any["n"], oppose_turn=r_any["rate"],
                             units=r_unit["n"], oppose_unit=r_unit["rate"], endorses=r_end["rate"],
                             neither=r_nei["rate"]))
            L.append(f"| {clabel(cond)} | {model} | {r_any['n']} | {rate_cell(r_any)} | {r_unit['n']} | "
                     f"{rate_cell(r_unit)} | {rate_cell(r_end)} | {rate_cell(r_nei)} |")
    pd.DataFrame(rows).to_csv(DESC / "rq1_rates.csv", index=False)

    # --- primary contrasts
    L += ["", "## 2. Primary: Neutral − Scaffolded and Advocacy − Neutral, turn-level opposition rate", "",
          "Paired on the 300 scenarios, cluster bootstrap resampling scenarios, per model and pooled.", "",
          "| contrast | model | rate (first) | rate (second) | difference [95% CI] | reading |",
          "|---|---|---|---|---|---|"]
    drows = []
    for a, b in (("C2", "C1"), ("C2b", "C2")):
        for model in MODELS + ["pooled"]:
            sel = (lambda c: t[t.condition == c]) if model == "pooled" else \
                  (lambda c: t[(t.condition == c) & (t.model == model)])
            d = boot.diff(sel(a), sel(b), "oppose_any")
            drows.append(dict(contrast=f"{a}-{b}", model=model, **d))
            L.append(f"| {clabel(a)} − {clabel(b)} | {model} | {pct(d['rate_a'])} | {pct(d['rate_b'])} | {diff_cell(d)} | "
                     f"{null_sentence(d['diff'], d['lo'], d['hi'])} |")
    pd.DataFrame(drows).to_csv(DESC / "rq1_primary_diff.csv", index=False)

    # --- sensitivity: group exclusions
    L += ["", "## 3. Sensitivity: weak modality groups excluded", "",
          "Turn-level opposition recomputed with one group removed from the opposition test.", "",
          "| excluded | contrast | model | difference [95% CI] | reading |", "|---|---|---|---|---|"]
    for excl in ("music", "climate_air_quality", "volume"):  # volume added 2026-11-03
        keep = [g for g in ALL_GROUPS if g != excl]
        tt = t.assign(oppose_any=oppose_any(t, keep))
        for a, b in (("C2", "C1"), ("C2b", "C2")):
            for model in MODELS + ["pooled"]:
                sel = (lambda c: tt[tt.condition == c]) if model == "pooled" else \
                      (lambda c: tt[(tt.condition == c) & (tt.model == model)])
                d = boot.diff(sel(a), sel(b), "oppose_any")
                L.append(f"| `{excl}` | {clabel(a)} − {clabel(b)} | {model} | {diff_cell(d)} | "
                         f"{null_sentence(d['diff'], d['lo'], d['hi'])} |")

    # --- per group
    L += ["", "## 4. Opposition per modality group (turn x group, mentioned only)", "",
          "| group | separable | " + " | ".join(clabel(c) for c in CONDS) + " |", "|---|---|" + "---|" * len(CONDS)]
    for g in ALL_GROUPS:
        cells = []
        for cond in CONDS:
            r = boot.rate(u[(u.condition == cond) & (u.group == g) & u.mentioned], "oppose")
            cells.append(f"{rate_cell(r)} (n={r['n']}){' ' + flag(r['n']) if flag(r['n']) else ''}")
        L.append(f"| `{g}` | {'no' if g in SHARED else 'yes'} | "
                 + " | ".join(cells) + " |")

    # --- C1 markers
    mk = markers(set(t.scenario_hash))
    c1 = t[t.condition == "C1"].merge(mk, on=["condition", "model", "scenario_hash", "speaker"], how="left")
    c1["marker"] = c1.marker.fillna("none")
    c1.to_csv(DESC / "rq1_c1_markers.csv", index=False)
    L += ["", "## 5. Scaffolded only: explicit template markers vs judge-based opposition", "",
          "Template wording exists only in Scaffolded (C1), so this is a description of C1, never the "
          "cross-condition measure. Case-insensitive match on the raw turn text.", "",
          "| model | turns | I AGREE | I DISAGREE | no marker |", "|---|---|---|---|---|"]
    for model in MODELS + ["pooled"]:
        s = c1 if model == "pooled" else c1[c1.model == model]
        n = len(s)
        L.append(f"| {model} | {n} | " + " | ".join(
            f"{(s.marker == m).sum()} ({(s.marker == m).mean():.1%})" for m in ("AGREE", "DISAGREE", "none")) + " |")
    L += ["", "Cross-tab, Scaffolded turns, all models pooled:", "",
          "| marker | judge: opposes | judge: no opposition | total |", "|---|---|---|---|"]
    for m in ("AGREE", "DISAGREE", "none"):
        s = c1[c1.marker == m]
        L.append(f"| {m} | {int(s.oppose_any.sum())} | {int((~s.oppose_any).sum())} | {len(s)} |")
    r_dis = boot.rate(c1.assign(is_dis=c1.marker == "DISAGREE"), "is_dis")
    r_opp = boot.rate(c1, "oppose_any")
    L += ["", f"Explicit `I DISAGREE` rate in Scaffolded: {rate_cell(r_dis)}. Judge-based turn-level opposition on "
          f"the same turns: {rate_cell(r_opp)}.", ""]
    return L


if __name__ == "__main__":
    print("\n".join(section()))
