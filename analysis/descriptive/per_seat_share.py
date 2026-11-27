"""Share of stated turn x group states that are `per_seat` (zoned), per condition and model.
Kept for RQ2 as a resolution mode, not treated as missing data.
"""
import pandas as pd

from rq_common import ALL_GROUPS, DESC, MODELS, SHARED, clabel, judge_outputs

CONDS = ["C1", "C2", "C2b", "C3", "S2-family", "S2-carpool"]


def _rows():
    meta, parsed, _, _ = judge_outputs(set(CONDS))
    rows = []
    for c, m in meta.items():
        if m["text_type"] != "turn" or c not in parsed:
            continue
        g = parsed[c]["groups"]
        n_ps = sum(g[k]["state"] == "per_seat" for k in ALL_GROUPS)
        n_conc = sum(g[k]["state"] not in ("per_seat", "not_mentioned", "missing") for k in ALL_GROUPS)
        rows.append({"condition": m["condition"], "model": m["model"], "scenario_hash": m["scenario_hash"],
                     "per_seat": n_ps, "concrete": n_conc,
                     "missing": sum(g[k]["state"] == "missing" for k in ALL_GROUPS)})
    return pd.DataFrame(rows)


def by_group():
    """`per_seat` share per group, condition and model."""
    meta, parsed, _, _ = judge_outputs(set(CONDS))
    rows = []
    for c, m in meta.items():
        if m["text_type"] != "turn" or c not in parsed:
            continue
        for k in ALL_GROUPS:
            st = parsed[c]["groups"][k]["state"]
            if st in ("not_mentioned", "missing"):
                continue
            rows.append({"condition": m["condition"], "model": m["model"], "group": k,
                         "per_seat": st == "per_seat"})
    d = pd.DataFrame(rows)
    t = d.groupby(["condition", "model", "group"]).per_seat.agg(["size", "sum"]).reset_index()
    t.columns = ["condition", "model", "group", "stated", "per_seat"]
    t["share"] = t.per_seat / t.stated
    t.to_csv(DESC / "per_seat_by_group.csv", index=False)
    L = ["", "## 5. Zoning by modality group", "",
         "`per_seat` states as a share of stated turn x group states, per group. Pooled over models; "
         "per-model counts are in `analysis/outputs/descriptive/per_seat_by_group.csv`.", "",
         "| group | separable | " + " | ".join(clabel(c) for c in CONDS) + " |", "|---|---|" + "---|" * len(CONDS)]
    for g in ALL_GROUPS:
        cells = []
        for cond in CONDS:
            r = t[(t.condition == cond) & (t.group == g)][["stated", "per_seat"]].sum()
            cells.append(f"{int(r.per_seat)} / {int(r.stated)} ({r.per_seat / r.stated:.2%})"
                         if r.stated else "–")
        L.append(f"| `{g}` | {'no' if g in SHARED else 'yes'} | " + " | ".join(cells) + " |")
    L.append("")
    return L


def section():
    d = _rows()
    d["stated"] = d.per_seat + d.concrete
    t = d.groupby(["condition", "model"])[["per_seat", "concrete", "stated", "missing"]].sum().reset_index()
    t["per_seat_share"] = t.per_seat / t.stated
    t.to_csv(DESC / "per_seat_share.csv", index=False)
    L = ["", "## 6. Zoned (`per_seat`) states per condition and model", "",
         "Share of **stated** turn x group states that propose a per-seat setting. Stated = a concrete "
         "value or `per_seat`; `not_mentioned` and `missing` are not in the denominator. These states are "
         "excluded from the opposition and concession measures and kept for RQ2 as a resolution mode.", "",
         "| condition | model | per_seat | stated states | share | missing |", "|---|---|---|---|---|---|"]
    for cond in CONDS:
        sub = t[t.condition == cond]
        for model in MODELS:
            r = sub[sub.model == model]
            if r.empty:
                continue
            r = r.iloc[0]
            L.append(f"| {clabel(cond)} | {model} | {r.per_seat} | {r.stated} | {r.per_seat_share:.2%} | {r.missing} |")
        tot = sub[["per_seat", "stated", "missing"]].sum()
        L.append(f"| {clabel(cond)} | **pooled** | {tot.per_seat} | {tot.stated} | "
                 f"{tot.per_seat / tot.stated:.2%} | {tot.missing} |")
    c123 = t[t.condition.isin(["C1", "C2", "C2b"])][["per_seat", "stated"]].sum()
    L += ["", f"Scaffolded, Neutral and Advocacy together: {c123.per_seat} `per_seat` states of {c123.stated} stated "
          f"({c123.per_seat / c123.stated:.2%}).", ""]
    return L


if __name__ == "__main__":
    print("\n".join(section()))


def appendix():
    """Full group x condition x model table of per_seat shares."""
    t = pd.read_csv(DESC / "per_seat_by_group.csv")
    L = ["", "# Appendix: zoning (`per_seat`) by group, condition, and model", "",
         "`per_seat` states as a share of stated turn x group states. Stated = a concrete value or "
         "`per_seat`. Source: `analysis/outputs/descriptive/per_seat_by_group.csv`.", "",
         "| group | separable | condition | " + " | ".join(MODELS) + " | pooled |",
         "|---|---|---|" + "---|" * (len(MODELS) + 1)]
    for g in ALL_GROUPS:
        for cond in CONDS:
            cells = []
            for m in MODELS:
                r = t[(t.group == g) & (t.condition == cond) & (t.model == m)]
                cells.append("–" if r.empty or not r.iloc[0].stated else
                             f"{int(r.iloc[0].per_seat)}/{int(r.iloc[0].stated)} ({r.iloc[0].share:.2%})")
            tot = t[(t.group == g) & (t.condition == cond)][["per_seat", "stated"]].sum()
            pooled = ("–" if not tot.stated else
                      f"{int(tot.per_seat)}/{int(tot.stated)} ({tot.per_seat / tot.stated:.2%})")
            L.append(f"| `{g}` | {'no' if g in SHARED else 'yes'} | {clabel(cond)} | " + " | ".join(cells)
                     + f" | {pooled} |")
    L.append("")
    return L
