"""E1 discussion gain (exploratory). W_pre = proposer's draft applied as the final
setting, W_post = aggregator output, W_C0 = C0 output (full-information reference). Raw paired differences
are primary; gain is a ratio of sums. No interpretation.
"""
import numpy as np
import pandas as pd

from common import MODELS, MULTI, OUT, SEATS, load, welfare
from rq4_retention import ref_drafts
from rq_common import Boot, ci, clabel, diff_cell, pct

METRICS = ["utilitarian", "egalitarian"]


def build():
    d = load(["C0"] + MULTI)
    drafts, finals, scen = d["drafts"], d["finals"], d["scen"]
    rows = []
    for cond in MULTI:
        for model in MODELS:
            for h, sc in scen.items():
                post, c0 = finals.get((cond, model, h)), finals.get(("C0", model, h))
                pre = drafts.get((cond, model, h, sc["proposer_seat"]))
                if post is None or c0 is None or pre is None:
                    continue
                for ref_kind, ref in (("primary", ref_drafts(cond)), ("own drafts", cond)):
                    refs = {s: drafts.get((ref, model, h, s)) for s in SEATS}
                    w = {name: welfare(st, refs) for name, st in (("pre", pre), ("post", post), ("c0", c0))}
                    if w["pre"][0] is None:
                        continue
                    row = {"condition": cond, "model": model, "scenario_hash": h, "ref_kind": ref_kind,
                           "ref": ref}
                    for i, m in enumerate(METRICS):
                        for name in ("pre", "post", "c0"):
                            row[f"{m}_{name}"] = w[name][i]
                        row[f"{m}_gain_num"] = row[f"{m}_post"] - row[f"{m}_pre"]
                        row[f"{m}_gain_den"] = row[f"{m}_c0"] - row[f"{m}_pre"]
                    rows.append(row)
    return pd.DataFrame(rows), d["failed"]


def per_hash(boot, sub, col):
    v = sub.groupby("scenario_hash")[col].sum().reindex(boot.hashes, fill_value=0).to_numpy(float)
    return v * getattr(boot, "w", 1.0)


def gain(boot, sub, m):
    num, den = per_hash(boot, sub, f"{m}_gain_num"), per_hash(boot, sub, f"{m}_gain_den")
    point = num.sum() / den.sum() if den.sum() > 0 else np.nan
    bn, bd = num[boot.idx].sum(1), den[boot.idx].sum(1)
    nonpos = float((bd <= 0).mean())
    lo, hi = ci(bn / bd) if nonpos == 0 else (np.nan, np.nan)
    return {"gain": point, "lo": lo, "hi": hi, "draws_den_nonpos": nonpos,
            "sum_num": num.sum(), "sum_den": den.sum()}


def gain_cell(g):
    if pd.isna(g["gain"]):
        return f"undefined (Σ denominator {g['sum_den']:+.2f} ≤ 0)"
    if pd.isna(g["lo"]):
        return f"{g['gain']:.2f} (no CI: {g['draws_den_nonpos']:.1%} of draws have Σ denominator ≤ 0)"
    return f"{g['gain']:.2f} [{g['lo']:.2f}, {g['hi']:.2f}]"


NOTE = ("**Contrast hierarchy.** The post outputs are built from the drafts after "
        "discussion; C0 is built from no draft. **W_post − W_pre is the primary E1 contrast.** W_C0 − W_pre, "
        "W_post − W_C0, and the gain (which divides by W_C0 − W_pre) are secondary.")


def table(df, boot, ref_kind, m):
    """Markdown rows and CSV rows for one reference kind and metric."""
    L, rows = [], []
    for cond in MULTI:
        for model in MODELS + ["pooled"]:
            sub = df[(df.ref_kind == ref_kind) & (df.condition == cond)]
            sub = sub if model == "pooled" else sub[sub.model == model]
            if sub.empty:
                continue
            col = lambda name: sub.assign(v=sub[f"{m}_{name}"])  # noqa: E731
            d1 = boot.diff(col("post"), col("pre"), "v")
            d2 = boot.diff(col("c0"), col("pre"), "v")
            d3 = boot.diff(col("post"), col("c0"), "v")
            den = sub[f"{m}_gain_den"]
            sign = f"{(den < 0).sum()} / {(den == 0).sum()} / {(den > 0).sum()}"
            g = gain(boot, sub, m)
            L.append(f"| {clabel(cond)} | {model} | {pct(d1['rate_b'])} | {pct(d1['rate_a'])} | "
                     f"{pct(d2['rate_a'])} | {diff_cell(d1)} | {diff_cell(d2)} | {diff_cell(d3)} | {sign} | "
                     f"{gain_cell(g)} |")
            rows.append({"ref_kind": ref_kind, "metric": m, "condition": cond, "model": model,
                         "w_pre": d1["rate_b"], "w_post": d1["rate_a"], "w_c0": d2["rate_a"],
                         **{f"{k}_{x}": d[x] for k, d in (("post_minus_pre", d1), ("c0_minus_pre", d2),
                                                          ("post_minus_c0", d3))
                            for x in ("diff", "lo", "hi")},
                         "den_neg": int((den < 0).sum()), "den_zero": int((den == 0).sum()),
                         "den_pos": int((den > 0).sum()), **g})
    return L, rows


HDR = ["| condition | model | W_pre | W_post | W_C0 | **W_post − W_pre** (primary) [95% CI] | "
       "W_C0 − W_pre [95% CI] | W_post − W_C0 [95% CI] | scenarios C0−pre <0 / =0 / >0 | gain [95% CI] |",
       "|---|---|---|---|---|---|---|---|---|---|"]


def section():
    df, failed = build()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "e1_scenario.csv", index=False)
    boot = Boot(sorted(df.scenario_hash.unique()))
    L = ["", "# E1: discussion gain (exploratory)", "",
         "W_pre = proposer's draft applied as the final setting, "
         "W_post = aggregator output, W_C0 = C0 output (full-information reference, not an optimum). "
         "RQ4 retention; positive differences = more of the reference drafts retained. "
         f"{len(df[df.ref_kind == 'primary'])} primary scenario rows; {failed} non-succeeded judge results.", "",
         NOTE, ""]
    rows = []
    for ref_kind in ("primary", "own drafts"):
        for m in METRICS:
            t, r = table(df, boot, ref_kind, m)
            L += [f"## {m.capitalize()} welfare, {ref_kind} reference drafts", ""] + HDR + t + [""]
            rows += r
    pd.DataFrame(rows).to_csv(OUT / "e1_summary.csv", index=False)
    L += ["Own-drafts rows favour W_pre and W_post, which were built from those drafts.", ""]
    return L


def weighted(df):
    """Quota-weighted robustness rows: primary reference drafts only."""
    from common import WBoot
    boot = WBoot(sorted(df.scenario_hash.unique()))
    L, rows = [], []
    for m in METRICS:
        t, r = table(df, boot, "primary", m)
        L += [f"### E1, {m} welfare, primary reference drafts (quota-weighted)", ""] + HDR + t + [""]
        rows += r
    return L, rows


if __name__ == "__main__":
    print("\n".join(section()))
