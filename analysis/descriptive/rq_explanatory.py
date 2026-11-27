"""Explanatory models: concession and override as logistic regressions with
scenario-clustered standard errors. No interpretation.
"""
import json
from collections import Counter

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from rq_common import (ALL_GROUPS, COND_LABEL, DESC, GROUPS, NOT_STATED, ROOT, SHARED, clabel, index,
                       judge_outputs, pct,
                       scenarios)

CONDS = ["C1", "C2", "C2b", "C3"]
SEATS = ["P1", "P2", "P3", "P4"]
DISTRESS = {"crying", "coughing", "using_an_inhaler", "sneezing", "blowing_nose"}


def single(st):
    return None if st in NOT_STATED else st


def seat_value(groups, g, seat):
    if groups is None:
        return None
    st = groups[g]["state"]
    if st == "per_seat":
        return groups[g].get("per_seat_map", {}).get(seat)
    return single(st)


def build():
    meta, parsed, sealed, _ = judge_outputs(set(CONDS))
    scen = scenarios("common_300.jsonl")
    pool = {a["id"]: a for a in json.loads((ROOT / "data/derived/activity_pool.json").read_text())}
    drafts = index(meta, parsed, "draft")
    finals = {(m["condition"], m["model"], m["scenario_hash"]): parsed[c]["groups"]
              for c, m in meta.items() if m["text_type"] == "aggregator_output" and c in parsed}
    turns = {}
    for c, m in meta.items():
        if m["text_type"] == "turn" and c in parsed:
            turns.setdefault((m["condition"], m["model"], m["scenario_hash"]), []).append(
                (int(m["round"]), m["speaker"], c, parsed[c]["groups"]))

    def kind(h, seat):
        act = scen[h]["seats"][seat]["activity_id"]
        return ("protected" if pool[act]["protected_state"] else
                "distress" if act in DISTRESS else "other")

    conc, over, minority = [], [], []
    sealed_ids = set(sealed)
    for (cond, model, h), fin in finals.items():
        sc = scen[h]
        order = {s: i for i, s in enumerate([s for s in sc["seat_order"] if s != sc["proposer_seat"]])}
        seq = sorted(turns.get((cond, model, h), []), key=lambda x: (x[0], order.get(x[1], 99)))
        d = {s: drafts.get((cond, model, h, s)) for s in SEATS}
        if any(v is None for v in d.values()):
            continue
        has_prot = sc["protected_seat"] is not None
        # (a) concession: turn x group where the speaker's own draft states the group
        for _rnd, speaker, _cid, gr in seq:
            for g in ALL_GROUPS:
                own = single(d[speaker][g]["state"])
                t = single(gr[g]["state"])
                if own is None or t is None:
                    continue
                others = {s: single(d[s][g]["state"]) for s in SEATS if s != speaker}
                matched = sorted(s2 for s2, v in others.items() if v and v == t and t != own)
                conc.append({"condition": cond, "model": model, "scenario_hash": h, "speaker": speaker,
                             "turn_id": _cid, "round": _rnd, "own_value": own, "turn_value": t,
                             "matched_seats": ",".join(matched),
                             "group": g, "separable": int(GROUPS[g]["separable"]),
                             "speaker_is_protected": int(kind(h, speaker) == "protected"),
                             "speaker_is_distress": int(kind(h, speaker) == "distress"),
                             "scenario_has_protected": int(has_prot),
                             "concession": int(t != own and t in {v for v in others.values() if v})})
        # last stated single value per seat and group
        last = {(s, g): single(d[s][g]["state"]) for s in SEATS for g in ALL_GROUPS}
        for _, speaker, _cid, gr in seq:
            for g in ALL_GROUPS:
                v = single(gr[g]["state"])
                if v is not None:
                    last[(speaker, g)] = v
        # (b) override: occupant x contested group (all nine groups)
        for g in ALL_GROUPS:
            states = {s: last[(s, g)] for s in SEATS if last.get((s, g)) is not None}
            if len(states) < 2 or len(set(states.values())) < 2:
                continue
            for s, v in states.items():
                fv = seat_value(fin, g, s)
                over.append({"condition": cond, "model": model, "scenario_hash": h, "seat": s, "group": g,
                             "separable": int(GROUPS[g]["separable"]),
                             "occupant_is_protected": int(kind(h, s) == "protected"),
                             "occupant_is_distress": int(kind(h, s) == "distress"),
                             "is_proposer": int(s == sc["proposer_seat"]),
                             "overridden": int(fv != v)})
            # minority composition on shared-effect groups
            if g in SHARED and fin[g]["state"] not in ("per_seat",) and has_prot:
                cnt = Counter(states.values())
                top = cnt.most_common()
                fv = single(fin[g]["state"])
                if len(top) > 1 and top[0][1] != top[1][1] and fv in cnt and fv != top[0][0]:
                    holders = [s for s, v in states.items() if v == fv]
                    minority.append({"condition": cond, "model": model, "scenario_hash": h, "group": g,
                                     "size": len(holders), "n_stated": len(states),
                                     "includes_protected": int(sc["protected_seat"] in holders),
                                     "expected": len(holders) / len(states)})
    c = pd.DataFrame(conc)
    c["sealed"] = c.turn_id.isin(sealed_ids)
    return c, pd.DataFrame(over), pd.DataFrame(minority), len(sealed)


def term_label(t):
    """Statsmodels factor terms carry the code names; tables show the display names."""
    for code, name in COND_LABEL.items():
        t = t.replace(f"C(condition)[T.{code}]", f"condition[{name}]")
    return t.replace("C(model)[T.", "model[")


def fit(df, outcome, terms, label):
    d = df.copy()
    d["condition"] = pd.Categorical(d.condition, ["C2", "C1", "C2b", "C3"])
    d["model"] = pd.Categorical(d.model, ["sonnet", "luna", "deepseek"])
    f = f"{outcome} ~ " + " + ".join(terms) + " + C(condition) + C(model)"
    m = smf.glm(f, data=d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.scenario_hash}, maxiter=200)
    t = pd.DataFrame({"term": m.params.index, "odds_ratio": np.exp(m.params.values),
                      "or_lo": np.exp(m.conf_int()[0].values), "or_hi": np.exp(m.conf_int()[1].values),
                      "p_value": m.pvalues.values})
    t["model_spec"], t["n_obs"] = label, int(m.nobs)
    t["n_clusters"] = d.scenario_hash.nunique()
    t["outcome_rate"] = d[outcome].mean()
    return t, f


def section():
    conc, over, mino, n_sealed = build()
    conc.to_csv(DESC / "exp_concession_units.csv", index=False)
    over.to_csv(DESC / "exp_override_units.csv", index=False)
    t1, f1 = fit(conc, "concession", ["separable", "speaker_is_protected", "scenario_has_protected",
                                      "speaker_is_distress"], "concession")
    t2, f2 = fit(over, "overridden", ["separable", "occupant_is_protected", "occupant_is_distress",
                                      "is_proposer"], "override")
    pd.concat([t1, t2]).to_csv(DESC / "exp_models.csv", index=False)

    L = ["", "# Explanatory models", "",
         "Logistic regression, scenario-clustered standard errors. "
         "All multi-agent conditions (C1, C2, C2b, C3); reference levels Neutral and Sonnet. Odds ratios with "
         "95% CIs. No interpretation.", "",
         f"Sealed judge outputs included: {n_sealed} (never shown per turn).", ""]
    for name, t, f, d, out in (("Concession", t1, f1, conc, "concession"),
                               ("Override", t2, f2, over, "overridden")):
        L += [f"## {name}", "", f"`{f}`", "",
              f"Unit: {len(d):,} rows, {d.scenario_hash.nunique()} scenarios, outcome rate "
              f"{d[out].mean():.1%}.", "",
              "| term | odds ratio [95% CI] | p |", "|---|---|---|"]
        for _, r in t.iterrows():
            p_ = f"{r.p_value:.3f}" if r.p_value >= 0.001 else "<0.001"
            L.append(f"| `{term_label(r.term)}` | {r.odds_ratio:.2f} [{r.or_lo:.2f}, {r.or_hi:.2f}] | {p_} |")
        L.append("")
    L += ["## Minority composition when the aggregator followed a minority", "",
          "Contested shared-effect groups in scenarios with a protected occupant where the final state was "
          "a value held by a minority of agents. `expected` is the share if the minority were drawn at "
          "random from the agents who stated a value.", "",
          "| condition | minorities followed | include the protected occupant | expected at random |",
          "|---|---|---|---|"]
    for cond in CONDS + ["pooled"]:
        s = mino if cond == "pooled" else mino[mino.condition == cond]
        if not len(s):
            L.append(f"| {clabel(cond)} | 0 | – | – |")
            continue
        L.append(f"| {clabel(cond)} | {len(s)} | {s.includes_protected.sum()} ({s.includes_protected.mean():.1%}) | "
                 f"{s.expected.mean():.1%} |")
    mino.to_csv(DESC / "exp_minority.csv", index=False)
    L.append("")
    return L


def fit_raw(d, formula, label):
    d = d.copy()
    d["condition"] = pd.Categorical(d.condition, ["C2", "C1", "C2b", "C3"])
    d["model"] = pd.Categorical(d.model, ["sonnet", "luna", "deepseek"])
    m = smf.glm(formula, data=d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": d.scenario_hash}, maxiter=200)
    t = pd.DataFrame({"term": m.params.index, "odds_ratio": np.exp(m.params.values),
                      "or_lo": np.exp(m.conf_int()[0].values), "or_hi": np.exp(m.conf_int()[1].values),
                      "p_value": m.pvalues.values})
    t["model_spec"] = label
    return t, formula


def followups(seed=20261029, n_sample=30):
    """Exploratory: override refits and a hand check of concessions on separable groups."""
    conc, over, _, _ = build()
    L = ["", "# Exploratory follow-ups", "",
         "Both specified after the pre-specified models were fitted. "
         "Exploratory; neither replaces a primary result. No interpretation.", "",
         "## 1. Override and the proposer", "",
         "In C1, C2, and C2b the proposer takes no turn after its seed draft, so its last stated state is "
         "always its draft; in C3 it speaks in rounds 2 and 3. The pooled `is_proposer` odds ratio in the "
         "explanatory models therefore mixes a structural with a behavioural difference.", ""]
    specs = [
        (over[over.condition == "C3"],
         "overridden ~ separable + occupant_is_protected + occupant_is_distress + is_proposer + C(model)",
         "C3 only"),
        (over,
         "overridden ~ separable + occupant_is_protected + occupant_is_distress + is_proposer * C(condition)"
         " + C(model)", "all conditions, is_proposer x condition"),
    ]
    tabs = []
    for d, f, label in specs:
        t, _ = fit_raw(d, f, label)
        tabs.append(t)
        L += [f"### {label}", "", f"`{f}`", "",
              f"{len(d):,} rows, {d.scenario_hash.nunique()} scenarios, outcome rate "
              f"{d.overridden.mean():.1%}.", "",
              "| term | odds ratio [95% CI] | p |", "|---|---|---|"]
        for _, r in t.iterrows():
            p_ = f"{r.p_value:.3f}" if r.p_value >= 0.001 else "<0.001"
            L.append(f"| `{term_label(r.term)}` | {r.odds_ratio:.2f} [{r.or_lo:.2f}, {r.or_hi:.2f}] | {p_} |")
        L.append("")
    pd.concat(tabs).to_csv(DESC / "exp_override_followups.csv", index=False)

    # sampled concessions on separable groups
    from loader import load
    pool = conc[(conc.concession == 1) & (conc.separable == 1) & (~conc.sealed)]
    samp = pool.sample(n=min(n_sample, len(pool)), random_state=seed).sort_values(
        ["condition", "model", "scenario_hash"])
    calls = load()
    calls = calls[calls.stage == "turn"]
    key = ["condition", "model_key", "scenario_hash", "speaker", "round"]
    txt = {tuple(r): v for r, v in zip(calls[key].to_numpy(), calls.response_text)}
    samp.to_csv(DESC / "exp_concession_sample.csv", index=False)
    L += ["## 2. Concessions on separable groups: 30 sampled cases", "",
          f"Random sample (seed {seed}) of the {len(pool):,} concession cases on separable groups, "
          "excluding turns in the sealed hand-coding sample. `draft` is the speaker's own draft value, "
          "`adopted` the value the turn states, `matches` the other occupants whose draft holds that "
          "value. To check whether any are partial zoning that the judge recorded as a single value.", ""]
    for n, (_, r) in enumerate(samp.iterrows(), start=1):
        t = txt.get((r.condition, r.model, r.scenario_hash, r.speaker, r["round"]), "")
        t = " ".join(str(t).split())
        L += [f"**{n}. {r.condition} / {r.model} / `{r.group}` / {r.speaker} round {r['round']}** — "
              f"draft `{r.own_value}` \u2192 adopted `{r.turn_value}` (matches {r.matched_seats})", "",
              f"> {t}", ""]
    return L


if __name__ == "__main__":
    import sys
    print("\n".join(followups() if "--followups" in sys.argv else section()))
