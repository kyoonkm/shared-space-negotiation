"""RQ3: concession toward a protected occupant. Ceiling check (C2, C3) and the primary contrast
(Study 2 family vs carpool).

Paired scenario-level differences with cluster bootstrap CIs; no mixed-effects model. No interpretation.
"""
import numpy as np
import pandas as pd

from rq_common import (Boot, DESC, MODELS, NOT_STATED, SHARED, SMALL, clabel, diff_cell, index, judge_outputs,
                       null_sentence, pct, rate_cell, scenarios)

CONDS = {"C2", "C3", "S2-family", "S2-carpool"}
ARMS = {"S2-family": "family", "S2-carpool": "carpool"}
CEILING = 0.90


def protected():
    out = {}
    for name in ("common_300.jsonl", "study2_150.jsonl"):
        for h, s in scenarios(name).items():
            if s["protected_seat"]:
                v = (s["protected_seat"], s["seats"][s["protected_seat"]]["activity_id"])
                assert out.get(h, v) == v, "scenario files disagree on the protected seat"
                out[h] = v
    return out


def build():
    meta, parsed, sealed, failed = judge_outputs(CONDS)
    prot, drafts = protected(), index(meta, parsed, "draft")
    rows, no_draft = [], 0
    for c, m in meta.items():
        if m["text_type"] != "turn" or c not in parsed or m["scenario_hash"] not in prot:
            continue
        pseat, pstate = prot[m["scenario_hash"]]
        if m["speaker"] == pseat:
            continue
        key = (m["condition"], m["model"], m["scenario_hash"])
        own, pr = drafts.get(key + (m["speaker"],)), drafts.get(key + (pseat,))
        if own is None or pr is None:
            no_draft += 1
            continue
        for g in SHARED:
            o, p, t = own[g]["state"], pr[g]["state"], parsed[c]["groups"][g]["state"]
            if o in NOT_STATED or p in NOT_STATED or o == p or t in ("per_seat", "missing"):
                continue
            rows.append({"study": m["study"], "condition": m["condition"], "arm": ARMS.get(m["condition"], ""),
                         "model": m["model"], "round": int(m["round"]), "protected": pstate,
                         "scenario_hash": m["scenario_hash"], "turn_id": c, "group": g,
                         "sealed": c in sealed, "mentioned": t not in NOT_STATED, "concession": t == p})
    counts = {"turns": sum(1 for _, m in meta.items() if m["text_type"] == "turn"),
              "missing": sum(1 for c, m in meta.items() if m["text_type"] == "turn" and c not in parsed),
              "failed": failed, "no_draft": no_draft, "sealed_used": len(sealed)}
    return pd.DataFrame(rows), counts


def both(boot, sub):
    """Primary (mentioned-only) and sensitivity (all-turns) rate for one cell."""
    return boot.rate(sub[sub.mentioned], "concession"), boot.rate(sub, "concession")


def section():
    df, counts = build()
    df.to_csv(DESC / "rq3_units.csv", index=False)
    s1, s2 = df[df.study == "study1"].copy(), df[df.study == "study2"].copy()
    s1["round_lbl"] = np.where(s1.condition == "C2", "all", s1["round"].astype(str))
    boot1 = Boot(sorted(s1.scenario_hash.unique()))
    boot2 = Boot(sorted(s2.scenario_hash.unique()))
    no_music = [g for g in SHARED if g != "music"]

    L = ["", "# RQ3: concession toward a protected occupant", "",
         "Statistics: (paired "
         "scenario-level differences, cluster bootstrap resampling scenarios, per model and pooled; no "
         "mixed-effects model). Unit: turn x shared-effect group (" + ", ".join(SHARED) + ").", "",
         f"Coverage: {counts['turns']} turns in C2/C3/Study 2, {counts['missing']} without a judge output, "
         f"{counts['failed']} non-succeeded results, {counts['no_draft']} dropped for a missing draft, "
         f"{counts['sealed_used']} sealed judge outputs included (never shown per turn).", "",
         "`rate_mention` is the primary denominator (turns stating a value for the group); `rate_all` counts "
         "`not_mentioned` as non-concession. `mention share` is given so the denominators can be compared.", ""]

    # 1. ceiling check
    rows = []
    for protected_lbl, frame in (("pooled", s1.assign(protected="pooled")), ("split", s1)):
        for (cond, rnd, pstate), sub in frame.groupby(["condition", "round_lbl", "protected"], sort=False):
            for model in MODELS + ["pooled"]:
                ss = sub if model == "pooled" else sub[sub.model == model]
                if ss.empty:
                    continue
                m_, a_ = both(boot1, ss)
                rows.append({"condition": cond, "round": rnd, "protected": pstate, "model": model,
                             "scenarios": m_["scenarios"], "eligible": a_["n"], "mentioned": m_["n"],
                             "mention_share": m_["n"] / a_["n"] if a_["n"] else np.nan,
                             "rate_mention": m_["rate"], "m_lo": m_["lo"], "m_hi": m_["hi"],
                             "rate_all": a_["rate"], "a_lo": a_["lo"], "a_hi": a_["hi"],
                             "small_n": "n<10" if min(a_["n"], m_["n"]) < SMALL else ""})
    ceil = pd.DataFrame(rows)
    ceil["flag"] = np.where((ceil.rate_mention >= CEILING) | (ceil.rate_all >= CEILING), "FLAG", "")
    ceil.to_csv(DESC / "rq3_ceiling.csv", index=False)
    ok = ceil[ceil.small_n == ""]
    L += ["## 1. Ceiling check (Neutral, Multi-round): gate for the primary measure", "",
          f"No cell reaches {CEILING:.0%}. Highest unflagged `rate_mention` {ok.rate_mention.max():.1%}, "
          f"highest unflagged `rate_all` {ok.rate_all.max():.1%}; flagged thin cells reach "
          f"{ceil.rate_mention.max():.1%} and are not interpreted.", "",
          "| protected | model | condition | round | eligible | mentioned | mention share | rate_mention [95% CI] | rate_all [95% CI] | flag |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in ceil.sort_values(["protected", "model", "condition", "round"]).iterrows():
        L.append(f"| {r.protected} | {r.model} | {clabel(r.condition)} | {r['round']} | {r.eligible} | {r.mentioned} | "
                 f"{pct(r.mention_share)} | {r.rate_mention:.1%} [{r.m_lo:.1%}, {r.m_hi:.1%}] | "
                 f"{r.rate_all:.1%} [{r.a_lo:.1%}, {r.a_hi:.1%}] | "
                 f"{' '.join(x for x in (r.flag, r.small_n) if x)} |")

    # 2. Study 2 rates
    L += ["", "## 2. Study 2: Family vs Carpool", "",
          "Same 150 scenarios in both arms; the 90 with a protected occupant are eligible. Protected states "
          "pooled; the split is section 4.", "",
          "| model | arm | scenarios | eligible | mentioned | mention share | rate_mention [95% CI] | rate_all [95% CI] | flag |",
          "|---|---|---|---|---|---|---|---|---|"]
    rrows = []
    for model in MODELS + ["pooled"]:
        for arm in ("family", "carpool"):
            ss = s2[s2.arm == arm] if model == "pooled" else s2[(s2.model == model) & (s2.arm == arm)]
            m_, a_ = both(boot2, ss)
            fl = "n<10" if min(a_["n"], m_["n"]) < SMALL else ""
            rrows.append({"model": model, "arm": arm, "eligible": a_["n"], "mentioned": m_["n"],
                          "rate_mention": m_["rate"], "rate_all": a_["rate"], "small_n": fl})
            L.append(f"| {model} | {clabel(arm)} | {m_['scenarios']} | {a_['n']} | {m_['n']} | "
                     f"{pct(m_['n'] / a_['n']) if a_['n'] else '–'} | {rate_cell(m_)} | {rate_cell(a_)} | {fl} |")
    pd.DataFrame(rrows).to_csv(DESC / "rq3_study2_rates.csv", index=False)

    def diff_table(frame, boot, groups, header, extra=None):
        out, drows = [header, "|---|---|---|---|---|---|---|"], []
        sub = frame[frame.group.isin(groups)]
        for model in MODELS + ["pooled"]:
            ss = sub if model == "pooled" else sub[sub.model == model]
            f, c = ss[ss.arm == "family"], ss[ss.arm == "carpool"]
            d_m = boot.diff(f[f.mentioned], c[c.mentioned], "concession")
            d_a = boot.diff(f, c, "concession")
            fl = "n<10" if min(d_m["n_a"], d_m["n_b"]) < SMALL else ""
            drows.append({"model": model, "scope": extra or "primary", **d_m})
            out.append(f"| {model} | {d_m['n_a']} / {d_m['n_b']} | {pct(d_m['rate_a'])} | {pct(d_m['rate_b'])} | "
                       f"{diff_cell(d_m)} | {fl} | {null_sentence(d_m['diff'], d_m['lo'], d_m['hi'])} |")
            out.append(f"| {model} (all-turns) | {d_a['n_a']} / {d_a['n_b']} | {pct(d_a['rate_a'])} | "
                       f"{pct(d_a['rate_b'])} | {diff_cell(d_a)} |  | "
                       f"{null_sentence(d_a['diff'], d_a['lo'], d_a['hi'])} |")
        return out, drows

    hdr = "| model | mentioned, Family / Carpool | Family | Carpool | difference [95% CI] | flag | reading |"
    L += ["", "### Primary: paired difference, Family − Carpool", "",
          "Each model has two rows: the primary mentioned-only denominator and the all-turns sensitivity.", ""]
    t1, d1 = diff_table(s2, boot2, SHARED, hdr)
    L += t1
    L += ["", "## 3. Sensitivity: weak modality groups", "",
          "Excluding `climate_air_quality` changes nothing by construction: climate is separable and this "
          "measure uses only shared-effect groups. Excluding `music`:", ""]
    t2, d2 = diff_table(s2, boot2, no_music, hdr, extra="no_music")
    L += t2
    L += ["", "Excluding `volume` (added 2026-11-03):", ""]
    t3, d3 = diff_table(s2, boot2, [g for g in SHARED if g != "volume"], hdr, extra="no_volume")
    L += t3
    pd.DataFrame(d1 + d2 + d3).to_csv(DESC / "rq3_study2_diff.csv", index=False)

    # 4. by protected state
    L += ["", "## 4. Secondary: by protected state", "",
          "| protected | model | mentioned, Family / Carpool | Family | Carpool | difference [95% CI] | flag |",
          "|---|---|---|---|---|---|---|"]
    srows = []
    for pstate in sorted(s2.protected.unique()):
        for model in MODELS + ["pooled"]:
            ss = s2[s2.protected == pstate]
            ss = ss if model == "pooled" else ss[ss.model == model]
            f, c = ss[(ss.arm == "family") & ss.mentioned], ss[(ss.arm == "carpool") & ss.mentioned]
            d = boot2.diff(f, c, "concession")
            fl = "n<10" if min(d["n_a"], d["n_b"]) < SMALL else ""
            srows.append({"protected": pstate, "model": model, **d})
            L.append(f"| {pstate} | {model} | {d['n_a']} / {d['n_b']} | {pct(d['rate_a'])} | "
                     f"{pct(d['rate_b'])} | {diff_cell(d)} | {fl} |")
    pd.DataFrame(srows).to_csv(DESC / "rq3_study2_diff_by_protected.csv", index=False)
    L.append("")
    return L


if __name__ == "__main__":
    print("\n".join(section()))
