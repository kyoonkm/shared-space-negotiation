"""Do Family and Carpool drafts differ more than same-prompt replicate drafts?
Read-only on shared-space-negotiation. Run with that repo's venv. Exploratory.
Replicates: C1, C2, C2b, C3 draft prompts are byte-identical on the same scenario and seat."""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path.home()/"code/shared-space-negotiation"
sys.path.insert(0, str(R/"analysis/discussion_effects"))
from common import load, SEATS, ALL_GROUPS, MODELS, SHARED
OUT = R/"analysis/outputs/discussion_effects"
REPS = ["C1", "C2", "C2b", "C3"]; ARMS = ["S2-family", "S2-carpool"]
s2 = sorted({json.loads(l)["scenario_hash"] for l in open(R/"scenarios/study2_150.jsonl") if l.strip()})
dr = load(REPS+ARMS)["drafts"]
rows = []
for (c, m, h, s), g in dr.items():
    if h in s2:
        for k in ALL_GROUPS:
            st = g[k]["state"]
            rows.append(dict(cond=c, model=m, h=h, seat=s, group=k, state=st))
D = pd.DataFrame(rows)
W = D.pivot_table(index=["model", "h", "seat", "group"], columns="cond", values="state", aggfunc="first").reset_index()
PAIRS = list(itertools.combinations(REPS, 2))
rng = np.random.default_rng(20261104); IDX = rng.integers(0, len(s2), (2000, len(s2)))
def per_scen(df, a, b, stated_only):
    d = df[df[a].notna() & df[b].notna()]
    if stated_only:
        d = d[(d[a] != "not_mentioned") & (d[b] != "not_mentioned")]
    g = (d[a] != d[b]).groupby(d.h)
    return g.sum().reindex(s2, fill_value=0).to_numpy(float), g.size().reindex(s2, fill_value=0).to_numpy(float)
out = []
for m in MODELS+["pooled"]:
    w = W if m == "pooled" else W[W.model == m]
    for label, ww in (("all groups", w), ("shared groups", w[w.group.isin(SHARED)])):
        for so in (False, True):
            na, da = per_scen(ww, *ARMS, so)
            reps = [per_scen(ww, a, b, so) for a, b in PAIRS]
            nr = sum(r[0] for r in reps); dd = sum(r[1] for r in reps)
            fc, base = na.sum()/da.sum(), nr.sum()/dd.sum()
            boot = na[IDX].sum(1)/da[IDX].sum(1) - nr[IDX].sum(1)/dd[IDX].sum(1)
            rr = [r[0].sum()/r[1].sum() for r in reps]
            out.append(dict(model=m, subset=label, denom="both stated" if so else "incl. not_mentioned", n=int(da.sum()),
                            fam_vs_car=fc, replicates=base, rep_min=min(rr), rep_max=max(rr), diff=fc-base,
                            lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5)))
T = pd.DataFrame(out); T.to_csv(OUT/"s2_draft_uptake_mismatch.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(T.round(3).to_string(index=False))
# marginal shift: TV distance of state distribution per group, arm vs arm, with scenario-swap permutation
def tv(df, a, b):
    t = 0
    for g, x in df.groupby("group"):
        pa = x[a].value_counts(normalize=True); pb = x[b].value_counts(normalize=True)
        t += .5*pa.sub(pb, fill_value=0).abs().sum()
    return t/df.group.nunique()
print("\nMarginal TV (avg over groups): arm pair, replicate pairs, permutation p")
perm = np.random.default_rng(1); mt = []
for m in MODELS:
    w = W[W.model == m]
    obs = tv(w, *ARMS); rt = [tv(w, a, b) for a, b in PAIRS]
    null = []
    for _ in range(1000):
        flip = pd.Series(perm.integers(0, 2, len(s2)).astype(bool), index=s2)
        f = w.h.map(flip).to_numpy()
        x = w[["group"]].copy(); x["a"] = np.where(f, w[ARMS[1]], w[ARMS[0]]); x["b"] = np.where(f, w[ARMS[0]], w[ARMS[1]])
        null.append(tv(x, "a", "b"))
    p = (1+sum(n >= obs for n in null))/1001
    mt.append(dict(model=m, tv_arms=obs, tv_rep_min=min(rt), tv_rep_max=max(rt), perm_null_mean=np.mean(null), p=p))
print(pd.DataFrame(mt).round(4).to_string(index=False))
pd.DataFrame(mt).to_csv(OUT/"s2_draft_uptake_tv.csv", index=False)
# per-group stated-state shifts
print("\nGroup shifts in state share, Family - Carpool (|diff| >= 3 pp), with scenario-bootstrap CI excluding 0")
for m in MODELS:
    w = W[W.model == m]
    for g, x in w.groupby("group"):
        for st in set(x[ARMS[0]].dropna())|set(x[ARMS[1]].dropna()):
            a = (x[ARMS[0]] == st).groupby(x.h).sum().reindex(s2, fill_value=0).to_numpy(float)
            b = (x[ARMS[1]] == st).groupby(x.h).sum().reindex(s2, fill_value=0).to_numpy(float)
            n = x.groupby("h").size().reindex(s2, fill_value=0).to_numpy(float)
            bd = (a[IDX].sum(1)-b[IDX].sum(1))/n[IDX].sum(1)
            dd = (a.sum()-b.sum())/n.sum(); lo, hi = np.percentile(bd, [2.5, 97.5])
            if abs(dd) >= .03 and (lo > 0 or hi < 0):
                print(f"  {m:9} {g:20} {st:14} {100*dd:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}]")
# text classifier, relationship words removed
try:
    import re
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    KW = re.compile(r"\b(family|families|relative|parents?|mother|father|sister|brother|siblings?|child|kids?|strangers?|shared ride|carpool|rideshare|fellow passengers?)\b", re.I)
    T_ = {}
    S = {"S2-family": "study2", "S2-carpool": "study2", **{c: "study1" for c in REPS}}
    for c, st in S.items():
        for m in MODELS:
            for l in open(R/f"runs/{st}/{c}/{m}/calls.jsonl"):
                r = json.loads(l)
                if r["stage"] == "draft" and not r.get("error") and r["scenario_hash"] in s2:
                    T_[(c, m, r["scenario_hash"], r["speaker"])] = r["response_text"] or ""
    print("\nText classifier AUC (5-fold, grouped by scenario; relationship words removed)")
    res = []
    for m in MODELS:
        for a, b in [tuple(ARMS)]+PAIRS:
            ks = [k for k in T_ if k[1] == m and k[0] in (a, b)]
            txt = [KW.sub(" ", T_[k]) for k in ks]; y = np.array([k[0] == a for k in ks]); grp = [k[2] for k in ks]
            X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(txt)
            pr = cross_val_predict(LogisticRegression(max_iter=2000, C=10), X, y, groups=grp, cv=GroupKFold(5), method="predict_proba")[:, 1]
            res.append(dict(model=m, a=a, b=b, auc=roc_auc_score(y, pr)))
    C = pd.DataFrame(res); C.to_csv(OUT/"s2_draft_uptake_auc.csv", index=False); print(C.round(3).to_string(index=False))
except ImportError as e:
    print("classifier skipped:", e)
