"""Lone preferences: reflection when voiced vs not voiced. Association only.
Run: .venv/bin/python analysis/baselines/voiced_reflection.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as B  # noqa: E402  (sets sys.path)
from common import ALL_GROUPS, MODELS, SEATS, value  # noqa: E402
from rq_common import Boot  # noqa: E402

OUT = B.ROOT / "results/baselines"
CONDS = B.STUDY1 + B.STUDY2


def units(d):
    rows = []
    for cond in CONDS:
        for model in MODELS:
            for h, sc in d["scen"].items():
                fin = d["finals"].get((cond, model, h))
                if fin is None:
                    continue
                dr = {s: d["drafts"][(cond, model, h, s)] for s in SEATS}
                seq = d["turns"].get((cond, model, h), [])
                for seat in SEATS:
                    for g in ALL_GROUPS:
                        dv = value(dr[seat], g, seat)
                        if dv is None or sum(value(dr[s], g, s) == dv for s in SEATS) != 1:
                            continue
                        others = [value(dr[s], g, s) for s in SEATS if s != seat]
                        rows.append({"condition": cond, "model": model, "scenario_hash": h, "group": g,
                                     "contested": any(v is not None for v in others),
                                     "proposer": seat == sc["proposer_seat"],
                                     "voiced": any(value(gr, g, seat) == dv for _, _, gr in seq),
                                     "own_voiced": any(spk == seat and value(gr, g, seat) == dv
                                                       for _, spk, gr in seq),
                                     "reflected": float(value(fin, g, seat) == dv)})
    return pd.DataFrame(rows)


def table(u):
    u = pd.concat([u, u[u.condition.isin(B.STUDY1)].assign(condition="Study 1, all"),
                   u[u.condition.isin(B.STUDY2)].assign(condition="S2")], ignore_index=True)
    strata = {"all": lambda t: t, "contested": lambda t: t[t.contested], "uncontested": lambda t: t[~t.contested],
              "non-proposer": lambda t: t[~t.proposer], "proposer": lambda t: t[t.proposer],
              "contested, non-proposer": lambda t: t[t.contested & ~t.proposer]}
    rows = []
    for cond in u.condition.unique():
        x = u[u.condition == cond]
        boot = Boot(sorted(x.scenario_hash.unique()))
        for model in MODELS + ["pooled"]:
            y = x if model == "pooled" else x[x.model == model]
            for name, fn in strata.items():
                s = fn(y)
                for measure in ("voiced", "own_voiced"):
                    a, b = s[s[measure]], s[~s[measure]]
                    ra, rb, dd = boot.rate(a, "reflected"), boot.rate(b, "reflected"), boot.diff(a, b, "reflected")
                    rows.append({"condition": cond, "model": model, "stratum": name, "measure": measure,
                                 "voiced_share": s[measure].mean() if len(s) else float("nan"),
                                 "n_voiced": len(a), "n_not": len(b),
                                 "reflected_voiced": ra["rate"], "voiced_lo": ra["lo"], "voiced_hi": ra["hi"],
                                 "reflected_not": rb["rate"], "not_lo": rb["lo"], "not_hi": rb["hi"],
                                 "diff": dd["diff"], "diff_lo": dd["lo"], "diff_hi": dd["hi"]})
    return pd.DataFrame(rows)


def main(d=None):
    d = d or B.load_all()
    u = units(d)
    t = table(u)
    t.to_csv(OUT / "lone_voiced_reflection.csv", index=False)
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_columns", 30)
    t = main()
    c = ["condition", "model", "stratum", "voiced_share", "n_voiced", "n_not", "reflected_voiced", "reflected_not",
         "diff", "diff_lo", "diff_hi"]
    v = t[t.measure == "voiced"]
    print(v[(v.condition == "C2")][c].round(3).to_string())
    print(v[(v.stratum.isin(["all", "contested"])) & (v.model.isin(["sonnet", "luna", "deepseek", "pooled"])) & (v.condition != "C2")][c].round(3).to_string())
    o = t[(t.measure == "own_voiced") & (t.condition == "C2") & (t.stratum.isin(["non-proposer", "contested, non-proposer"]))]
    print(o[c].round(3).to_string())
