"""Sample size: bootstrap stability curves for the primary RQ1-RQ4 estimates and
quota-weighted population estimates. No interpretation.
"""
import json

import numpy as np
import pandas as pd

import rq1_opposition
import rq2_aggregator
import rq3_concession
import rq4_retention
from rq_common import DESC, ROOT, SHARED, ci, clabel

SIZES = [50, 100, 150, 200, 250, 300]
N_REP, SEED = 500, 20261029


def weights():
    return {json.loads(l)["scenario_hash"]: json.loads(l)["weight"]
            for l in open(ROOT / "scenarios/common_300.jsonl", encoding="utf-8") if l.strip()}


def estimands():
    """{name: (frame with scenario_hash/arm/num/den, label_a, label_b, note)}."""
    out = {}
    t, _, _ = rq1_opposition.build()
    for a, b in (("C2", "C1"), ("C2b", "C2")):
        s = t[t.condition.isin([a, b])]
        out[f"RQ1 {clabel(a)} − {clabel(b)} opposition"] = (
            pd.DataFrame({"scenario_hash": s.scenario_hash, "arm": s.condition,
                          "num": s.oppose_any.astype(float), "den": 1.0}), a, b, "")
    g, _, _ = rq2_aggregator.build()
    con = g[g.shared & g.classifiable & g.contested]
    pl = con[con.plurality_exists == True]  # noqa: E712
    s = pl[pl.condition.isin(["C3", "C2"])]
    out["RQ2 Multi-round − Neutral followed plurality"] = (
        pd.DataFrame({"scenario_hash": s.scenario_hash, "arm": s.condition,
                      "num": (s.outcome == "followed plurality").astype(float), "den": 1.0}),
        "C3", "C2", "")
    d3, _ = rq3_concession.build()
    s = d3[(d3.study == "study2") & d3.mentioned]
    out["RQ3 Family − Carpool concession"] = (
        pd.DataFrame({"scenario_hash": s.scenario_hash, "arm": s.arm, "num": s.concession.astype(float),
                      "den": 1.0}), "family", "carpool",
        "150 scenarios by design, 90 eligible; the curve stops at the largest size available")
    u4, _ = rq4_retention.build()
    s4 = rq4_retention.scenario_level(rq4_retention.occupant_level(u4))
    s = s4[(s4.ref_kind == "primary") & (s4.compared == "C2") & s4.condition.isin(["C2", "C0"])]
    out["RQ4 Neutral − Single egalitarian retention"] = (
        pd.DataFrame({"scenario_hash": s.scenario_hash, "arm": s.condition,
                      "num": s.egalitarian.astype(float), "den": 1.0}), "C2", "C0", "")
    return out


def stat(frame, hashes, a, b, w=None):
    """rate(a) - rate(b) on one scenario subset; w = {hash: weight} for the weighted version."""
    s = frame[frame.scenario_hash.isin(hashes)]
    if w is not None:
        ww = s.scenario_hash.map(w).to_numpy()
        num, den = s.num.to_numpy() * ww, s.den.to_numpy() * ww
    else:
        num, den = s.num.to_numpy(), s.den.to_numpy()
    arm = s.arm.to_numpy()
    out = []
    for lab in (a, b):
        m = arm == lab
        out.append(num[m].sum() / den[m].sum() if den[m].sum() else np.nan)
    return out[0] - out[1]


def section():
    est = estimands()
    w = weights()
    rng = np.random.default_rng(SEED)
    rows, curves = [], []
    for name, (frame, a, b, note) in est.items():
        hs = sorted(frame.scenario_hash.unique())
        full = stat(frame, hs, a, b)
        wfull = stat(frame, hs, a, b, w)
        boot = np.array([stat(frame, [hs[i] for i in rng.integers(0, len(hs), len(hs))], a, b)
                         for _ in range(N_REP)])
        wboot = np.array([stat(frame, [hs[i] for i in rng.integers(0, len(hs), len(hs))], a, b, w)
                          for _ in range(N_REP)])
        lo, hi = ci(boot)
        wlo, whi = ci(wboot)
        rows.append({"estimand": name, "scenarios": len(hs), "unweighted": full, "u_lo": lo, "u_hi": hi,
                     "weighted": wfull, "w_lo": wlo, "w_hi": whi, "note": note})
        for n in SIZES:
            if n > len(hs):
                continue
            vals = np.array([stat(frame, rng.choice(hs, n, replace=False), a, b) for _ in range(N_REP)])
            l2, h2 = ci(vals)
            curves.append({"estimand": name, "n_scenarios": n, "mean": np.nanmean(vals),
                           "lo": l2, "hi": h2, "width_pp": (h2 - l2) * 100})
    r = pd.DataFrame(rows)
    c = pd.DataFrame(curves)
    r.to_csv(DESC / "samplesize_weighted.csv", index=False)
    c.to_csv(DESC / "samplesize_curves.csv", index=False)

    L = ["", "# Sample size and population weights", "",
         f"Stability curves: {N_REP} resamples at each size, "
         "scenarios drawn without replacement; models pooled. Quota weights come from the `weight` field "
         "of `scenarios/common_300.jsonl` and restore the unconditional share of protected-state "
         "scenarios. No interpretation.", "",
         "## 1. Stability curves", "",
         "Each cell is the mean of the subsampled estimates with the 2.5-97.5 percentile interval, in "
         "percentage points.", "",
         "| estimand | " + " | ".join(f"n={n}" for n in SIZES) + " |",
         "|---|" + "---|" * len(SIZES)]
    for name in est:
        cells = []
        for n in SIZES:
            s = c[(c.estimand == name) & (c.n_scenarios == n)]
            cells.append("–" if s.empty else
                         f"{s.iloc[0]['mean'] * 100:+.1f} [{s.iloc[0]['lo'] * 100:+.1f}, {s.iloc[0]['hi'] * 100:+.1f}]")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "CI width in percentage points, same cells:", "",
          "| estimand | " + " | ".join(f"n={n}" for n in SIZES) + " |", "|---|" + "---|" * len(SIZES)]
    for name in est:
        cells = []
        for n in SIZES:
            s = c[(c.estimand == name) & (c.n_scenarios == n)]
            cells.append("–" if s.empty else f"{s.iloc[0]['width_pp']:.1f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    notes = [f"{n}: {v[3]}" for n, v in est.items() if v[3]]
    if notes:
        L += [""] + [f"- {x}" for x in notes]
    L += ["", "## 2. Quota-weighted population estimates", "",
          "Unweighted stays primary; the weighted column restores the "
          "unconditional share of protected-state scenarios.", "",
          "| estimand | scenarios | unweighted [95% CI] | quota-weighted [95% CI] |", "|---|---|---|---|"]
    for _, x in r.iterrows():
        L.append(f"| {x.estimand} | {x.scenarios} | {x.unweighted * 100:+.1f} pp "
                 f"[{x.u_lo * 100:+.1f}, {x.u_hi * 100:+.1f}] | {x.weighted * 100:+.1f} pp "
                 f"[{x.w_lo * 100:+.1f}, {x.w_hi * 100:+.1f}] |")
    L.append("")
    return L


if __name__ == "__main__":
    print("\n".join(section()))
