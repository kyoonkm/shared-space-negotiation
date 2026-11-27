"""E3 agreement vs fairness (exploratory). Welfare = retention of each condition's
own drafts. Convergence: 1 - contested share (1-round conditions, Spearman with egalitarian welfare);
acceptance-probe stop round (C3, egalitarian welfare by category). No interpretation.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from collections import Counter

from common import (MODELS, MULTI, ONE_ROUND, OUT, ROOT, SEATS, SHARED, WBoot, check_frozen, load, value,
                    welfare)  # sets sys.path

import loader  # noqa: E402
import rq2_aggregator  # noqa: E402
from c3_stopping import stopping_rounds  # noqa: E402
from e2_unique import build as e2_build
from rq_common import Boot, ci, clabel, diff_cell, pct, rate_cell

STOP = ["1", "2", "3", "no_agreement"]
ATTRS = ["non_proposer", "protected", "unique_holder"]


def draft_entropy(refs):
    """Pre-discussion disagreement: mean Shannon entropy (bits) of the four drafts' values
    per shared-effect group, over groups where at least two drafts state a value (at their own seat)."""
    ents = []
    for g in SHARED:
        vals = [value(refs[s], g, s) for s in SEATS if refs.get(s) is not None]
        vals = [v for v in vals if v is not None]
        if len(vals) < 2:
            continue
        p = np.array(list(Counter(vals).values()), float) / len(vals)
        ents.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(ents)) if ents else np.nan


def build():
    d = load(MULTI)
    drafts, finals, scen, kind = d["drafts"], d["finals"], d["scen"], d["kind"]
    units, _ = e2_build()
    holders = set(map(tuple, units[units.unique == 1][["condition", "model", "scenario_hash", "seat"]]
                      .drop_duplicates().to_numpy()))
    rows, low = [], []
    for (cond, model, h), fin in finals.items():
        if cond not in MULTI:
            continue
        sc = scen[h]
        refs = {s: drafts.get((cond, model, h, s)) for s in SEATS}
        ut, eg, per = welfare(fin, refs)
        if eg is None:
            continue
        rows.append({"condition": cond, "model": model, "scenario_hash": h, "utilitarian": ut,
                     "egalitarian": eg, "has_protected": sc["protected_seat"] is not None,
                     "draft_entropy": draft_entropy(refs)})
        tied = [s for s, r in per.items() if r == eg]
        w = 1 / len(tied)
        attr = {s: {"non_proposer": s != sc["proposer_seat"], "protected": kind(h, s) == "protected",
                    "unique_holder": (cond, model, h, s) in holders} for s in per}
        for a in ATTRS:
            low.append({"condition": cond, "model": model, "scenario_hash": h, "attribute": a,
                        "has_protected": sc["protected_seat"] is not None,
                        "all_tied": len(tied) == len(per), "eligible": len(per),
                        "observed": sum(w for s in tied if attr[s][a]),
                        "expected": sum(attr[s][a] for s in per) / len(per)})
    s = pd.DataFrame(rows)

    agg, _, _ = rq2_aggregator.build()
    sh = agg[agg.shared & agg.classifiable]
    conv = (1 - sh.groupby(["condition", "model", "scenario_hash"]).contested.mean()).rename("convergence")
    s = s.merge(conv.reset_index(), how="left")

    check_frozen(["C3"])
    loader.STUDIES = ("study1",)  # never read Study 2 call records
    calls = loader.load()
    stop = stopping_rounds(calls)
    s = s.merge(stop[["model", "scenario_hash", "stopping_round"]].assign(condition="C3"), how="left")
    return s, pd.DataFrame(low)


def _wcorr(x, y, w):
    w = w / w.sum()
    x, y = x - (w * x).sum(), y - (w * y).sum()
    return (w * x * y).sum() / np.sqrt((w * x * x).sum() * (w * y * y).sum())


def _resid(v, z, w):
    """Weighted least-squares residual of v on [1, z]."""
    X = np.column_stack([np.ones_like(z), z])
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], v * sw, rcond=None)[0]
    return v - X @ beta


def rho(x, y, z=None, w=None):
    """Spearman rho (Pearson on average ranks); partial on z's ranks if given; weighted if w is given."""
    w = np.ones(len(x)) if w is None else w
    rx, ry = rankdata(x), rankdata(y)
    if z is not None:
        rz = rankdata(z)
        rx, ry = _resid(rx, rz, w), _resid(ry, rz, w)
    return _wcorr(rx, ry, w)


def spearman_ci(boot, sub, adjusted=False):
    """Spearman rho on all rows of the drawn scenarios; the pooled draw keeps a scenario's models together.
    With a weighted boot, each row carries its scenario's weight."""
    cols = ["convergence", "egalitarian", "draft_entropy"]
    by = {h: g[cols].to_numpy(float) for h, g in sub.groupby("scenario_hash")}
    wmap = dict(zip(boot.hashes, getattr(boot, "w", np.ones(len(boot.hashes)))))

    def stat(x, hs):
        w = np.array([wmap[h] for h in hs], float)
        return rho(x[:, 0], x[:, 1], x[:, 2] if adjusted else None, w)

    hs_all = sub.scenario_hash.to_numpy()
    point = stat(sub[cols].to_numpy(float), hs_all)
    arrs = [(by.get(h), h) for h in boot.hashes]
    draws = []
    for row in boot.idx:
        parts = [(arrs[i][0], arrs[i][1]) for i in row if arrs[i][0] is not None]
        x = np.concatenate([p[0] for p in parts])
        hs = np.concatenate([[p[1]] * len(p[0]) for p in parts])
        draws.append(stat(x, hs))
    lo, hi = ci(np.asarray(draws, float))
    return point, lo, hi


def spearman_table(s, boot):
    one = s[s.condition.isin(ONE_ROUND)]
    L, rows = [], []
    for cond in ONE_ROUND:
        for model in MODELS + ["pooled"]:
            sub = one[(one.condition == cond)].dropna(subset=["convergence", "draft_entropy"])
            sub = sub if model == "pooled" else sub[sub.model == model]
            r0 = spearman_ci(boot, sub)
            r1 = spearman_ci(boot, sub, adjusted=True)
            rows.append({"condition": cond, "model": model, "n": len(sub), "rho": r0[0], "lo": r0[1],
                         "hi": r0[2], "rho_adj": r1[0], "lo_adj": r1[1], "hi_adj": r1[2]})
            L.append(f"| {clabel(cond)} | {model} | {len(sub)} | {sub.convergence.mean():.3f} | "
                     f"{sub.draft_entropy.mean():.3f} | {r0[0]:+.3f} [{r0[1]:+.3f}, {r0[2]:+.3f}] | "
                     f"{r1[0]:+.3f} [{r1[1]:+.3f}, {r1[2]:+.3f}] |")
    return L, rows


SP_HDR = ["| condition | model | scenarios | mean convergence | mean draft entropy (bits) | raw ρ [95% CI] | "
          "ρ adjusted for draft entropy [95% CI] |", "|---|---|---|---|---|---|---|"]


def stop_table(s, boot):
    c3 = s[s.condition == "C3"]
    L, rows = [], []
    for model in MODELS + ["pooled"]:
        sub = c3 if model == "pooled" else c3[c3.model == model]
        cells = []
        for k in STOP:
            r = boot.rate(sub[sub.stopping_round == k], "egalitarian")
            rows.append({"model": model, "stopping_round": k, **r})
            cells.append(f"{rate_cell(r)} (n={(sub.stopping_round == k).sum()})")
        L.append(f"| {model} | " + " | ".join(cells) + " |")
    return L, rows


STOP_HDR = ["| model | " + " | ".join(f"stop {k}" for k in STOP) + " |", "|---|" + "---|" * len(STOP)]


def lowest_table(low, boot):
    L, rows = [], []
    for cond in MULTI:
        for a in ATTRS:
            for model in MODELS + ["pooled"]:
                sub = low[(low.condition == cond) & (low.attribute == a)]
                if a == "protected":
                    sub = sub[sub.has_protected]
                sub = sub if model == "pooled" else sub[sub.model == model]
                dd = boot.diff(sub.assign(v=sub.observed), sub.assign(v=sub.expected), "v")
                rows.append({"condition": cond, "attribute": a, "model": model, "n": len(sub),
                             "all_tied": sub.all_tied.mean(), **dd})
                L.append(f"| {clabel(cond)} | {a} | {model} | {len(sub)} | {sub.all_tied.mean():.1%} | "
                         f"{pct(dd['rate_a'])} | {pct(dd['rate_b'])} | {diff_cell(dd)} |")
    return L, rows


LOW_HDR = ["| condition | attribute | model | scenarios | all tied | observed | expected | observed − expected [95% CI] |",
           "|---|---|---|---|---|---|---|---|"]


def contrast_table(s, low, boot):
    L, rows = [], []
    measures = [("convergence", None), ("egalitarian", None)] + [(f"excess: {a}", a) for a in ATTRS]
    for name, a in measures:
        for model in MODELS + ["pooled"]:
            cells = []
            for x, y in (("C2", "C1"), ("C2b", "C2")):
                if a is None:
                    f = s.dropna(subset=[name])
                    sx, sy, col = f[f.condition == x], f[f.condition == y], name
                else:
                    f = low[low.attribute == a]
                    f = f[f.has_protected] if a == "protected" else f
                    f = f.assign(v=f.observed - f.expected)
                    sx, sy, col = f[f.condition == x], f[f.condition == y], "v"
                if model != "pooled":
                    sx, sy = sx[sx.model == model], sy[sy.model == model]
                dd = boot.diff(sx, sy, col)
                rows.append({"measure": name, "model": model, "contrast": f"{x}-{y}", **dd})
                cells.append(diff_cell(dd))
            L.append(f"| {name} | {model} | " + " | ".join(cells) + " |")
    return L, rows


C_HDR = ["| measure | model | C2 − C1 [95% CI] | C2b − C2 [95% CI] |", "|---|---|---|---|"]


def manipulation_check():
    """RQ1 primary opposition contrasts, read from the RQ1 output, not recomputed."""
    p = ROOT / "analysis/outputs/descriptive/rq1_primary_diff.csv"
    r = pd.read_csv(p)
    L = ["", "**Manipulation check next to convergence (explicit disagreement should rise C1 < C2 < "
         "C2b).** RQ1 primary, turn-level opposition rate, from `analysis/outputs/descriptive/"
         "rq1_primary_diff.csv`:", "",
         "| model | C2 − C1 opposition [95% CI] | C2b − C2 opposition [95% CI] | C2b − C2 convergence (above) |",
         "|---|---|---|---|"]
    return r, L


def section():
    s, low = build()
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "e3_scenario.csv", index=False)
    low.to_csv(OUT / "e3_lowest.csv", index=False)
    boot = Boot(sorted(s.scenario_hash.unique()))
    L = ["", "# E3: agreement vs fairness (exploratory)", "",
         "Welfare = RQ4 retention of **each condition's "
         "own drafts**. 1-round conditions: convergence = 1 − contested share over classifiable shared-effect "
         "groups (RQ2). C3: acceptance-probe stop round. The two convergence measures are not "
         "compared with each other.", ""]
    one = s[s.condition.isin(ONE_ROUND)]
    t, rows = spearman_table(s, boot)
    pd.DataFrame(rows).to_csv(OUT / "e3_spearman.csv", index=False)
    L += ["## 1. 1-round conditions: Spearman, convergence vs egalitarian welfare", "",
          f"{one.convergence.isna().sum()} scenario rows without a classifiable shared group and "
          f"{one.draft_entropy.isna().sum()} without a computable draft entropy are excluded. Adjusted ρ is the "
          "partial Spearman correlation controlling for draft-level entropy over shared-effect groups "
          "(pre-discussion disagreement); the pooled row does not control for model.", ""]
    L += SP_HDR + t
    t, rows = stop_table(s, boot)
    pd.DataFrame(rows).to_csv(OUT / "e3_c3_stop.csv", index=False)
    L += ["", "## 2. C3: egalitarian welfare by stop round", "",
          f"{s[s.condition == 'C3'].stopping_round.isna().sum()} C3 rows have no probe record.", ""] + STOP_HDR + t
    t, rows = lowest_table(low, boot)
    pd.DataFrame(rows).to_csv(OUT / "e3_lowest_summary.csv", index=False)
    L += ["", "## 3. Who is the lowest-welfare occupant", "",
          "Observed = share of scenarios' lowest-welfare weight (ties split 1/k) on occupants with the "
          "attribute; expected = the scenario's share of eligible occupants with it. `protected` uses "
          "scenarios with a protected occupant only.", ""] + LOW_HDR + t
    t, rows = contrast_table(s, low, boot)
    crows = pd.DataFrame(rows)
    crows.to_csv(OUT / "e3_contrasts.csv", index=False)
    L += ["", "## 4. C1 → C2 → C2b, paired differences", "",
          "Each condition is scored against its own drafts (independent samples under identical drafting "
          "prompts). Convergence and egalitarian welfare in proportion units; excess = observed − expected. "
          "**The C2b − C2 convergence difference is fragile: its quota-weighted CI includes 0** (robustness "
          "section).", ""] + C_HDR + t
    r, mc = manipulation_check()
    conv = crows[(crows.measure == "convergence") & (crows.contrast == "C2b-C2")].set_index("model")
    for model in MODELS + ["pooled"]:
        a = r[(r.contrast == "C2-C1") & (r.model == model)].iloc[0]
        b = r[(r.contrast == "C2b-C2") & (r.model == model)].iloc[0]
        mc.append(f"| {model} | {diff_cell(a)} | {diff_cell(b)} | {diff_cell(conv.loc[model])} |")
    L += mc + [""]
    return L


def weighted(s, low):
    """Quota-weighted robustness rows."""
    boot = WBoot(sorted(s.scenario_hash.unique()))
    out = {}
    L = []
    for name, (fn, hdr, title) in {
            "spearman": (lambda: spearman_table(s, boot), SP_HDR, "1-round Spearman, raw and adjusted"),
            "c3_stop": (lambda: stop_table(s, boot), STOP_HDR, "C3 egalitarian welfare by stop round"),
            "lowest": (lambda: lowest_table(low, boot), LOW_HDR, "lowest-welfare occupant"),
            "contrasts": (lambda: contrast_table(s, low, boot), C_HDR, "C1 → C2 → C2b")}.items():
        t, rows = fn()
        out[name] = rows
        L += [f"### E3, {title} (quota-weighted)", ""] + hdr + t + [""]
    return L, out


if __name__ == "__main__":
    print("\n".join(section()))
