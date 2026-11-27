"""E2 shared vs unique preferences (exploratory). Unit: occupant x group its own
draft states. Outcome order: reflected > conceded > silently dropped > overridden. No interpretation.
Per-turn judge outputs are never printed.
"""
import pandas as pd

from common import ALL_GROUPS, GROUPS, MODELS, MULTI, OUT, SEATS, load, value
from rq4_retention import ref_drafts
from rq_common import Boot, clabel, diff_cell, pct, rate_cell
from rq_explanatory import fit_raw

OUTCOMES = ["reflected", "conceded", "silently_dropped", "overridden"]
UNSTATED = {"not_mentioned", "missing"}


def build():
    d = load(MULTI)
    drafts, finals, turns, scen, kind = d["drafts"], d["finals"], d["turns"], d["scen"], d["kind"]
    rows = []
    for (cond, model, h), fin in finals.items():
        if cond not in MULTI:
            continue
        sc = scen[h]
        dr = {s: drafts.get((cond, model, h, s)) for s in SEATS}
        if any(v is None for v in dr.values()):
            continue
        seq = turns.get((cond, model, h), [])
        for seat in SEATS:
            for g in ALL_GROUPS:
                dv = value(dr[seat], g, seat)
                if dv is None:
                    continue
                k = sum(value(dr[s], g, s) == dv for s in SEATS)
                mentioned = any(value(gr, g, seat) == dv for _, _, gr in seq)
                discussed = any(gr[g]["state"] not in UNSTATED for _, _, gr in seq)
                own = [value(gr, g, seat) for _, spk, gr in seq if spk == seat]
                if value(fin, g, seat) == dv:
                    outcome = "reflected"
                elif any(v is not None and v != dv for v in own):
                    outcome = "conceded"
                elif not discussed:
                    outcome = "silently_dropped"
                else:
                    outcome = "overridden"
                rows.append({"condition": cond, "model": model, "scenario_hash": h, "seat": seat,
                             "group": g, "k": k, "unique": int(k == 1),
                             "separable": int(GROUPS[g]["separable"]),
                             "occupant_is_protected": int(kind(h, seat) == "protected"),
                             "is_proposer": int(seat == sc["proposer_seat"]),
                             "sealed_turn_in_scenario": (cond, model, h) in d["sealed_scen"],
                             "mentioned": int(mentioned), "discussed": int(discussed), "outcome": outcome,
                             **{o: int(outcome == o) for o in OUTCOMES}})
    return pd.DataFrame(rows), d["n_sealed"]


TERMS = "unique + separable + occupant_is_protected + is_proposer + C(seat)"


def models(u):
    outs = []
    for outcome in ["mentioned"] + OUTCOMES:
        for cond in ["pooled"] + MULTI:
            sub = u if cond == "pooled" else u[u.condition == cond]
            terms = TERMS
            if outcome == "conceded":
                sub = sub[sub.is_proposer == 0]  # the proposer cannot concede in 1-round conditions
                terms = terms.replace(" + is_proposer", "")
            f = f"{outcome} ~ {terms}" + (" + C(condition)" if cond == "pooled" else "") + " + C(model)"
            try:
                t, _ = fit_raw(sub, f, f"{outcome} / {cond}")
            except Exception as e:  # report a failed fit, do not hide it
                t = pd.DataFrame([{"term": f"FIT FAILED: {type(e).__name__}: {e}", "model_spec":
                                   f"{outcome} / {cond}"}])
            t["outcome"], t["condition"], t["n_obs"] = outcome, cond, len(sub)
            t["n_clusters"] = sub.scenario_hash.nunique()
            outs.append(t)
    return pd.concat(outs, ignore_index=True)


def section():
    u, n_sealed = build()
    OUT.mkdir(parents=True, exist_ok=True)
    u.to_csv(OUT / "e2_units.csv", index=False)
    boot = Boot(sorted(u.scenario_hash.unique()))
    L = ["", "# E2: shared vs unique preferences (exploratory)", "",
         "Unit: occupant x modality group its own draft states "
         f"({len(u)} units). k = number of the four drafts stating the same value (1 = unique). "
         "Outcomes are mutually exclusive in the order reflected > conceded > silently dropped > overridden. "
         f"Turn states include the {n_sealed} sealed hand-coding turns in counts only. `reflected` rises with "
         "k by construction (a shared value is more likely to be the plurality); `mentioned` = a "
         "single-holder preference visible to all is voiced (not a hidden-profile design).", ""]

    L += ["## 1. Units by k", "", "| condition | k=1 | k=2 | k=3 | k=4 |", "|---|---|---|---|---|"]
    for cond in MULTI:
        c = u[u.condition == cond].k.value_counts()
        L.append(f"| {clabel(cond)} | " + " | ".join(f"{c.get(k, 0)}" for k in (1, 2, 3, 4)) + " |")

    rows = []
    for sub_n, (title, sub_fn) in zip("abc", (("all occupants", lambda x: x),
                                              ("non-proposers", lambda x: x[x.is_proposer == 0]),
                                              ("proposer", lambda x: x[x.is_proposer == 1]))):
        L += ["", f"## 2{sub_n}. Outcome shares by uniqueness, {title} (models pooled)", "",
              "| condition | unique (k=1)? | units | mentioned | reflected | conceded | silently dropped | overridden |",
              "|---|---|---|---|---|---|---|---|"]
        for cond in MULTI:
            for uq in (1, 0):
                s = sub_fn(u[(u.condition == cond) & (u.unique == uq)])
                cells = []
                for o in ["mentioned"] + OUTCOMES:
                    r = boot.rate(s, o)
                    cells.append(rate_cell(r))
                    rows.append({"subset": title, "condition": cond, "model": "pooled", "unique": uq,
                                 "outcome": o, **r})
                L.append(f"| {clabel(cond)} | {'yes' if uq else 'no'} | {len(s)} | " + " | ".join(cells) + " |")

    L += ["", "## 3. Unique − shared, per model (all occupants)", "",
          "Difference in rate between unique and shared units on the same scenario draw.", "",
          "| condition | model | mentioned | reflected | conceded | silently dropped | overridden |",
          "|---|---|---|---|---|---|---|"]
    for cond in MULTI:
        for model in MODELS + ["pooled"]:
            s = u[u.condition == cond]
            s = s if model == "pooled" else s[s.model == model]
            cells = []
            for o in ["mentioned"] + OUTCOMES:
                dd = boot.diff(s[s.unique == 1], s[s.unique == 0], o)
                cells.append("–" if pd.isna(dd["diff"]) else
                             f"{dd['diff'] * 100:+.1f} pp [{dd['lo'] * 100:+.1f}, {dd['hi'] * 100:+.1f}]")
                rows.append({"subset": "unique-shared", "condition": cond, "model": model, "outcome": o, **dd})
            L.append(f"| {clabel(cond)} | {model} | " + " | ".join(cells) + " |")
    pd.DataFrame(rows).to_csv(OUT / "e2_rates.csv", index=False)

    m = models(u)
    m.to_csv(OUT / "e2_models.csv", index=False)
    L += ["", "## 4. Logistic models, scenario-clustered SEs (odds ratios)", "",
          f"`outcome ~ {TERMS} + C(condition) + C(model)` pooled (reference C2, Sonnet), and per condition "
          "without the condition term. `conceded` is fitted on non-proposers without `is_proposer`. Full "
          "coefficient tables: `e2_models.csv`.", "",
          "| outcome | fit | n | unique OR [95% CI] | separable OR | protected OR | proposer OR |",
          "|---|---|---|---|---|---|---|"]
    for (o, cond), t in m.groupby(["outcome", "condition"], sort=False):
        t = t.set_index("term")

        def cell(term):
            if term not in t.index or pd.isna(t.loc[term].get("odds_ratio")):
                return "–"
            r = t.loc[term]
            return f"{r.odds_ratio:.2f} [{r.or_lo:.2f}, {r.or_hi:.2f}]"
        failed = [i for i in t.index if str(i).startswith("FIT FAILED")]
        if failed:
            L.append(f"| {o} | {clabel(cond)} | {t.n_obs.iloc[0]} | {failed[0]} | | | |")
            continue
        L.append(f"| {o} | {clabel(cond)} | {t.n_obs.iloc[0]} | {cell('unique')} | {cell('separable')} | "
                 f"{cell('occupant_is_protected')} | {cell('is_proposer')} |")
    L += c0_section(boot)
    return L


def build_c0():
    """Kept rate of draft preferences in a multi-agent final vs C0, both scored against the RQ4 reference
    drafts. k is counted within the reference drafts."""
    d = load(["C0"] + MULTI)
    drafts, finals, scen = d["drafts"], d["finals"], d["scen"]
    rows = []
    for cond in MULTI:
        ref = ref_drafts(cond)
        for model in MODELS:
            for h in scen:
                fx, f0 = finals.get((cond, model, h)), finals.get(("C0", model, h))
                dr = {s: drafts.get((ref, model, h, s)) for s in SEATS}
                if fx is None or f0 is None or any(v is None for v in dr.values()):
                    continue
                for seat in SEATS:
                    for g in ALL_GROUPS:
                        dv = value(dr[seat], g, seat)
                        if dv is None:
                            continue
                        k = sum(value(dr[s], g, s) == dv for s in SEATS)
                        rows.append({"condition": cond, "ref": ref, "model": model, "scenario_hash": h,
                                     "seat": seat, "group": g, "k": k, "unique": int(k == 1),
                                     "kept_multi": int(value(fx, g, seat) == dv),
                                     "kept_c0": int(value(f0, g, seat) == dv)})
    return pd.DataFrame(rows)


def c0_table(c, boot):
    L, rows = [], []
    for cond in MULTI:
        for model in MODELS + ["pooled"]:
            s = c[c.condition == cond]
            s = s if model == "pooled" else s[s.model == model]
            cells = []
            for uq in (1, 0):
                x = s[s.unique == uq]
                dd = boot.diff(x.assign(v=x.kept_multi), x.assign(v=x.kept_c0), "v")
                rows.append({"condition": cond, "model": model, "unique": uq, "units": len(x), **dd})
                cells += [f"{len(x)}", pct(dd["rate_a"]), pct(dd["rate_b"]), diff_cell(dd)]
            L.append(f"| {clabel(cond)} | {s.ref.iloc[0]} | {model} | " + " | ".join(cells) + " |")
    return L, rows


C0_HDR = ["| condition | reference drafts | model | unique units | unique kept, multi-agent | unique kept, C0 | "
          "unique: multi − C0 [95% CI] | shared units | shared kept, multi-agent | shared kept, C0 | "
          "shared: multi − C0 [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|---|"]


def c0_section(boot):
    c = build_c0()
    c.to_csv(OUT / "e2_c0_units.csv", index=False)
    t, rows = c0_table(c, boot)
    pd.DataFrame(rows).to_csv(OUT / "e2_c0.csv", index=False)
    return ["", "## 5. Kept rate of unique preferences: multi-agent vs C0", "",
            "Both finals are scored against the RQ4 reference "
            "drafts (C2 drafts for Scaffolded, C1 drafts otherwise), and k is counted within those drafts, so "
            "units differ from sections 1-4. Paired on the scenario draw.", ""] + C0_HDR + t + [""]


def weighted(u):
    """Quota-weighted robustness rows."""
    from common import WBoot
    boot = WBoot(sorted(u.scenario_hash.unique()))
    L = ["### E2, unique − shared (quota-weighted)", "",
         "| condition | model | mentioned | reflected | conceded | silently dropped | overridden |",
         "|---|---|---|---|---|---|---|"]
    rows = []
    for cond in MULTI:
        for model in MODELS + ["pooled"]:
            s = u[u.condition == cond]
            s = s if model == "pooled" else s[s.model == model]
            cells = []
            for o in ["mentioned"] + OUTCOMES:
                dd = boot.diff(s[s.unique == 1], s[s.unique == 0], o)
                cells.append(diff_cell(dd))
                rows.append({"table": "unique-shared", "condition": cond, "model": model, "outcome": o, **dd})
            L.append(f"| {clabel(cond)} | {model} | " + " | ".join(cells) + " |")
    c = pd.read_csv(OUT / "e2_c0_units.csv")
    t, r = c0_table(c, boot)
    rows += [{"table": "vs C0", **x} for x in r]
    L += ["", "### E2, kept rate vs C0 (quota-weighted)", ""] + C0_HDR + t + [""]
    return L, rows


if __name__ == "__main__":
    print("\n".join(section()))
