"""Rates, paired differences and three-model verdicts on one scenario draw per study."""
import numpy as np
import pandas as pd

from build import STUDY1, STUDY2
from common import MODELS, WEIGHTS
from rq_common import Boot, ci

RATIOS = {"utilitarian": ("u", "one"), "egalitarian": ("e", "one"),
          "lone_reflect": ("lone_k", "lone_n"), "common_reflect": ("common_k", "common_n"),
          "lone_contested_reflect": ("lone_c_k", "lone_c_n"), "lone_uncontested_reflect": ("lone_u_k", "lone_u_n"),
          "md_lone": ("md_lone_k", "md_lone_n"), "md_none": ("md_none_k", "md_none_n"),
          "md_protected": ("md_prot_k", "md_prot_n"), "md_other": ("md_other_k", "md_other_n"),
          "protected_reflect": ("prot_k", "prot_n"),
          "at_u": ("at_u", "one"), "at_e": ("at_e", "one"), "reach_u": ("reach_u", "one"),
          "reach_e": ("reach_e", "one")}
GAPS = {"common_minus_lone": ("common_reflect", "lone_reflect"), "md_lone_minus_none": ("md_lone", "md_none"),
        "md_protected_minus_other": ("md_protected", "md_other")}
COLS = sorted({c for pair in RATIOS.values() for c in pair})
CONDS = ["C0"] + STUDY1 + STUDY2 + ["S2"]


class Cells:
    """Scenario-aligned arrays for (scheme, condition, setting, model), models pooled by summing."""

    def __init__(self, df, weighted=False):
        self.boots = {}
        self.a = {}
        s2 = df[df.condition.isin(STUDY2)].assign(condition="S2")
        df = pd.concat([df, s2], ignore_index=True)
        for (scheme, cond, setting, model), g in df.groupby(["scheme", "condition", "setting", "model"]):
            self.a[(scheme, cond, setting, model)] = g.groupby("scenario_hash")[COLS].sum()
        self.weighted = weighted

    def boot(self, hashes):
        key = tuple(hashes)
        if key not in self.boots:
            self.boots[key] = Boot(list(hashes))
        return self.boots[key]

    def frame(self, scheme, cond, setting, model):
        if model != "pooled":
            return self.a.get((scheme, cond, setting, model))
        parts = [self.a.get((scheme, cond, setting, m)) for m in MODELS]
        parts = [p for p in parts if p is not None]
        return sum(parts) if parts else None

    def draws(self, scheme, cond, setting, model, metric):
        """(point, bootstrap draws)."""
        if metric in GAPS:
            a, b = GAPS[metric]
            pa, da = self.draws(scheme, cond, setting, model, a)
            pb, db = self.draws(scheme, cond, setting, model, b)
            return pa - pb, da - db
        f = self.frame(scheme, cond, setting, model)
        n, d = RATIOS[metric]
        num, den = f[n].to_numpy(float), f[d].to_numpy(float)
        if self.weighted:
            w = np.array([WEIGHTS[h] for h in f.index], float)
            num, den = num * w, den * w
        idx = self.boot(sorted(f.index)).idx
        with np.errstate(invalid="ignore", divide="ignore"):
            point = num.sum() / den.sum() if den.sum() else np.nan
            return point, num[idx].sum(1) / den[idx].sum(1)


def present(c, scheme, cond, setting):
    return (scheme, cond, setting, MODELS[0]) in c.a


def metrics_table(c, schemes):
    rows = []
    for scheme in schemes:
        for cond in CONDS:
            for setting in sorted({k[2] for k in c.a if k[0] == scheme and k[1] == cond}):
                for model in MODELS + ["pooled"]:
                    n = len(c.frame(scheme, cond, setting, model))
                    for metric in list(RATIOS) + list(GAPS):
                        p, dr = c.draws(scheme, cond, setting, model, metric)
                        lo, hi = ci(dr)
                        rows.append({"scheme": scheme, "condition": cond, "setting": setting, "model": model,
                                     "metric": metric, "estimate": p, "lo": lo, "hi": hi, "scenarios": n})
    return pd.DataFrame(rows)


PAIRS = [("final", "B1"), ("final", "B1_ref"), ("final", "O_egal"), ("final", "O_util"), ("B1", "O_egal"),
         ("B1", "O_util"), ("opening", "B1"), ("opening", "final"), ("single", "B1"), ("final", "single"),
         ("single", "O_egal"), ("single", "O_util"), ("final", "B2"), ("final", "O_egal_zoned"),
         ("O_egal", "O_util"), ("O_egal_leximin", "O_egal")]
CONTRAST_METRICS = ["utilitarian", "egalitarian", "lone_reflect", "common_reflect", "lone_contested_reflect",
                    "lone_uncontested_reflect", "protected_reflect", "md_lone", "md_none", "md_protected",
                    "common_minus_lone", "md_lone_minus_none", "md_protected_minus_other"]


def contrasts_table(c, schemes, pairs=PAIRS, metrics=CONTRAST_METRICS):
    rows = []
    for scheme in schemes:
        for cond in CONDS:
            for a, b in pairs:
                if a == "final" and cond == "C0":
                    continue
                if not (present(c, scheme, cond, a) and present(c, scheme, cond, b)):
                    continue
                for model in MODELS + ["pooled"]:
                    for metric in metrics:
                        pa, da = c.draws(scheme, cond, a, model, metric)
                        pb, db = c.draws(scheme, cond, b, model, metric)
                        lo, hi = ci(da - db)
                        rows.append({"scheme": scheme, "condition": cond, "a": a, "b": b, "model": model,
                                     "metric": metric, "a_est": pa, "b_est": pb, "diff": pa - pb, "lo": lo,
                                     "hi": hi})
    return pd.DataFrame(rows)


def mechanical_share(c, scheme):
    """Share of the final setting's gap that the baseline already produces: gap(baseline) / gap(final)."""
    rows = []
    for cond in CONDS:
        main = "single" if cond == "C0" else "final"
        for base in ("B1", "O_egal", "O_util"):
            for model in MODELS + ["pooled"]:
                for metric in ("common_minus_lone", "md_lone_minus_none"):
                    pa, da = c.draws(scheme, cond, base, model, metric)
                    pb, db = c.draws(scheme, cond, main, model, metric)
                    lo, hi = ci(da / db)
                    rows.append({"scheme": scheme, "condition": cond, "evaluated": main, "baseline": base,
                                 "model": model, "metric": metric, "gap_baseline": pa, "gap_evaluated": pb,
                                 "share": pa / pb, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def decomposition(df, schemes):
    """Avoidable gap (O_egal - evaluated min), the same against O_util's mean, reach, and lost lone preferences."""
    df = df.assign(arm=df.condition)  # S2 pools both arms: an arm stays a separate row within a scenario
    s2 = df[df.condition.isin(STUDY2)].assign(condition="S2")
    df = pd.concat([df, s2], ignore_index=True)
    rows = []
    for scheme in schemes:
        d = df[df.scheme == scheme]
        for cond in [x for x in CONDS if x in set(d.condition)]:
            main = "single" if cond == "C0" else "final"
            x = d[d.condition == cond]
            m = x[x.setting == main].groupby(["arm", "model", "scenario_hash"]).first()
            oe = x[x.setting == "O_egal"].groupby(["arm", "model", "scenario_hash"]).first()
            ou = x[x.setting == "O_util"].groupby(["arm", "model", "scenario_hash"]).first()
            t = pd.DataFrame({"gap_e": oe.e - m.e, "gap_u": ou.u - m.u, "per_seat": m.has_per_seat,
                              "at_e": m.at_e, "at_u": m.at_u, "reach_e": m.reach_e, "reach_u": m.reach_u,
                              "lost": m.lost_n, "lost_egal": m.lost_O_egal_k, "lost_util": m.lost_O_util_k,
                              "lost_b1": m.lost_B1_k, "lone_n": m.lone_n}).reset_index()
            boot = Boot(sorted(t.scenario_hash.unique()))

            def stat(sub, num, den):
                a = sub.groupby("scenario_hash")[[num] + ([den] if den else [])].sum() \
                    .reindex(boot.hashes, fill_value=0)
                n = a[num].to_numpy(float)
                dn = a[den].to_numpy(float) if den else sub.groupby("scenario_hash").size() \
                    .reindex(boot.hashes, fill_value=0).to_numpy(float)
                lo, hi = ci(n[boot.idx].sum(1) / dn[boot.idx].sum(1))
                return n.sum() / dn.sum(), lo, hi

            for model in MODELS + ["pooled"]:
                y = t if model == "pooled" else t[t.model == model]
                for name, sub, num, den in (
                        ("avoidable_gap_min (O_egal - evaluated)", y, "gap_e", None),
                        ("avoidable_gap_min, cabin-wide evaluated only", y[~y.per_seat], "gap_e", None),
                        ("gap_mean (O_util - evaluated)", y, "gap_u", None),
                        ("gap_mean, cabin-wide evaluated only", y[~y.per_seat], "gap_u", None),
                        ("share at best minimum (=)", y, "at_e", None), ("share at best mean (=)", y, "at_u", None),
                        ("share reaching best minimum (>=)", y, "reach_e", None),
                        ("share reaching best mean (>=)", y, "reach_u", None),
                        ("lone lost in evaluated setting", y, "lost", "lone_n"),
                        ("of lost lone: O_egal reflects", y, "lost_egal", "lost"),
                        ("of lost lone: O_util reflects", y, "lost_util", "lost"),
                        ("of lost lone: B1 reflects", y, "lost_b1", "lost")):
                    p, lo, hi = stat(sub, num, den)
                    rows.append({"scheme": scheme, "condition": cond, "evaluated": main, "model": model,
                                 "measure": name, "estimate": p, "lo": lo, "hi": hi,
                                 "scenarios": sub.scenario_hash.nunique(), "rows": len(sub)})
    return pd.DataFrame(rows)


def agreement(units):
    """Per contested shared feature: how often the final setting agrees with B1."""
    u = units.copy()
    s2 = u[u.condition.isin(STUDY2)].assign(condition="S2")
    u = pd.concat([u, s2], ignore_index=True)
    rows = []
    for cond in CONDS:
        x = u[u.condition == cond]
        boot = Boot(sorted(x.scenario_hash.unique()))
        for model in MODELS + ["pooled"]:
            y = x if model == "pooled" else x[x.model == model]
            for group in sorted(y.group.unique()) + ["all shared"]:
                z = y if group == "all shared" else y[y.group == group]
                z = z[~z.final_unstated]
                for name, sub in (("no ties", z[~z.tie]), ("ties count 1/2", z)):
                    r = boot.rate(sub, "agree")
                    rows.append({"condition": cond, "model": model, "group": group, "unit": name, "n": r["n"],
                                 "agree": r["rate"], "lo": r["lo"], "hi": r["hi"],
                                 "n_ties": int(sub.tie.sum()), "n_per_seat": int(sub.per_seat.sum())})
    return pd.DataFrame(rows)


def voicing(v):
    v = v.copy()
    s1 = v[v.condition.isin(STUDY1)].assign(condition="Study 1, all")
    s2 = v[v.condition.isin(STUDY2)].assign(condition="S2")
    v = pd.concat([v, s1, s2], ignore_index=True)
    rows = []
    for cond in v.condition.unique():
        x = v[v.condition == cond].assign(any_holder=lambda t: t.any_holder.astype(float),
                                          own_agent=lambda t: t.own_agent.astype(float))
        boot = Boot(sorted(x.scenario_hash.unique()))
        for model in MODELS + ["pooled"]:
            y = x if model == "pooled" else x[x.model == model]
            for unit, sub in (("non-proposers", y[~y.proposer]), ("all occupants", y)):
                for measure in ("any_holder", "own_agent"):
                    d = boot.diff(sub[sub.lone], sub[~sub.lone], measure)
                    a, b = boot.rate(sub[sub.lone], measure), boot.rate(sub[~sub.lone], measure)
                    rows.append({"condition": cond, "model": model, "unit": unit, "measure": measure,
                                 "lone": a["rate"], "lone_lo": a["lo"], "lone_hi": a["hi"],
                                 "common": b["rate"], "common_lo": b["lo"], "common_hi": b["hi"],
                                 "lone_minus_common": d["diff"], "diff_lo": d["lo"], "diff_hi": d["hi"],
                                 "n_lone": a["n"], "n_common": b["n"]})
    return pd.DataFrame(rows)


def sentence_check(df):
    """Discussion sentence: at the best average vs at the best minimum, and the size of each miss (paired)."""
    d = df[df.scheme == "own"].assign(arm=lambda t: t.condition)
    d = pd.concat([d, d[d.condition.isin(STUDY2)].assign(condition="S2")], ignore_index=True)
    rows = []
    for cond in CONDS:
        main = "single" if cond == "C0" else "final"
        x = d[d.condition == cond]
        k = ["arm", "model", "scenario_hash"]
        m = x[x.setting == main].set_index(k)
        t = pd.DataFrame({"at": m.at_u - m.at_e, "reach": m.reach_u - m.reach_e,
                          "miss": (x[x.setting == "O_egal"].set_index(k).e - m.e)
                          - (x[x.setting == "O_util"].set_index(k).u - m.u),
                          "at_u": m.at_u, "at_e": m.at_e, "reach_u": m.reach_u, "reach_e": m.reach_e}).reset_index()
        boot = Boot(sorted(t.scenario_hash.unique()))
        for model in MODELS + ["pooled"]:
            y = t if model == "pooled" else t[t.model == model]
            r = {c: boot.rate(y, c) for c in ("at", "reach", "miss", "at_u", "at_e", "reach_u", "reach_e")}
            rows.append({"condition": cond, "evaluated": main, "model": model,
                         **{f"{c}_{v}": r[c][w] for c in r for v, w in (("est", "rate"), ("lo", "lo"), ("hi", "hi"))}})
    return pd.DataFrame(rows)


def verdicts(con):
    """The reading rules on lone reflection, per cell, with the two-oracle comparison beside them."""
    c = con[con.scheme == "own"]

    def get(cond, a, b, model, metric):
        return c[(c.condition == cond) & (c.a == a) & (c.b == b) & (c.model == model) & (c.metric == metric)].iloc[0]

    def sign(r):
        return "CI includes 0" if r.lo <= 0 <= r.hi else ("final lower" if r.hi < 0 else "final higher")

    rows = []
    for cond in STUDY1 + STUDY2 + ["S2"]:
        for model in MODELS + ["pooled"]:
            row = {"condition": cond, "model": model}
            for metric in ("lone_reflect", "common_reflect", "egalitarian", "utilitarian", "common_minus_lone",
                           "md_lone_minus_none"):
                for b in ("B1", "O_egal", "O_util"):
                    r = get(cond, "final", b, model, metric)
                    row[f"{metric}|final-{b}"] = sign(r)
            rows.append(row)
    return pd.DataFrame(rows)
