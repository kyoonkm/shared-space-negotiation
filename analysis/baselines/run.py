"""Single entry point: non-LLM baselines and oracles. No model calls.

Run: .venv/bin/python analysis/baselines/run.py
Reads frozen runs and judge outputs; writes only under results/baselines/. Fails if an existing paper number
does not reproduce or a sanity assertion fails.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as B  # noqa: E402  (sets sys.path)
from common import MODELS  # noqa: E402
import stats as T  # noqa: E402
import figures  # noqa: E402
import report  # noqa: E402
import voiced_reflection  # noqa: E402

ROOT = B.ROOT
OUT = ROOT / "results/baselines"
STORED = ROOT / "analysis/outputs/discussion_effects"


def check(rows, label, stored, ours, tol=1e-9):
    ok = abs(stored - ours) <= tol
    rows.append({"check": label, "stored": stored, "recomputed": ours, "match": ok})


def reproduce(m, agr):
    """Every recomputed point estimate must equal the stored output of the existing code."""
    rows = []

    def get(scheme, cond, setting, model, metric):
        r = m[(m.scheme == scheme) & (m.condition == cond) & (m.setting == setting) & (m.model == model)
              & (m.metric == metric)]
        return float(r.estimate.iloc[0])

    e1 = pd.read_csv(STORED / "e1_summary.csv")
    for r in e1.itertuples():
        scheme = "reference" if r.ref_kind == "primary" else "own"
        for col, setting in (("w_pre", "opening"), ("w_post", "final"), ("w_c0", "single")):
            check(rows, f"e1 {r.ref_kind} {r.metric} {r.condition} {r.model} {setting}", getattr(r, col),
                  get(scheme, r.condition, setting, r.model, r.metric))
    e2 = pd.read_csv(STORED / "e2_rates.csv")
    e2 = e2[(e2.subset == "all occupants") & (e2.outcome == "reflected")]
    for r in e2.itertuples():
        metric = "lone_reflect" if r.unique == 1 else "common_reflect"
        check(rows, f"e2 {r.condition} {metric}", r.rate, get("own", r.condition, "final", "pooled", metric))
    g = pd.read_csv(STORED / "e3_lowest_groups.csv")
    for r in g.itertuples():
        cond = {"S2-family": "S2-family", "S2-carpool": "S2-carpool"}.get(r.condition, r.condition)
        check(rows, f"e3 {cond} {r.model} md_lone", r.holders, get("own", cond, "final", r.model, "md_lone"))
        check(rows, f"e3 {cond} {r.model} md_none", r.non_holders, get("own", cond, "final", r.model, "md_none"))
    t2 = pd.read_csv(STORED / "social_choice_t2.csv")
    for r in t2.itertuples():
        main = "single" if r.condition == "C0" else "final"
        check(rows, f"sc {r.condition} {r.model} at_u", r.at_u_rate, get("own", r.condition, main, r.model, "at_u"))
        check(rows, f"sc {r.condition} {r.model} at_e", r.at_e_rate, get("own", r.condition, main, r.model, "at_e"))
        check(rows, f"sc {r.condition} {r.model} u_gap", r.u_gap_rate,
              get("own", r.condition, main, r.model, "utilitarian") - get("own", r.condition, "O_util", r.model, "utilitarian"))
        check(rows, f"sc {r.condition} {r.model} e_gap", r.e_gap_rate,
              get("own", r.condition, main, r.model, "egalitarian") - get("own", r.condition, "O_egal", r.model, "egalitarian"))
    t1 = pd.read_csv(STORED / "social_choice_t1.csv")
    a = agr[(agr.group == "all shared") & (agr.unit == "no ties")].set_index(["condition", "model"])
    for r in t1.itertuples():
        check(rows, f"sc {r.condition} {r.model} matched", r.matched_rate, a.loc[(r.condition, r.model), "agree"])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "reproduction_check.csv", index=False)
    bad = out[~out.match]
    if len(bad):
        print(bad.to_string())
        raise SystemExit(f"{len(bad)} of {len(out)} stored numbers did not reproduce")
    print(f"reproduction: {len(out)} of {len(out)} stored numbers match")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = B.load_all()
    rows, sanity, units = B.build(d)
    weak_rows, weak_san, _ = B.build(d, exclude=B.WEAK)
    df, un = pd.DataFrame(rows), pd.DataFrame(units)
    weak = pd.DataFrame(weak_rows)
    df.to_csv(OUT / "scenario_level.csv.gz", index=False)

    san = pd.DataFrame(sanity + weak_san)
    summ = san.groupby(["scheme", "condition", "setting"]).agg(
        rows=("per_seat", "size"), per_seat=("per_seat", "sum"), above_min=("above_e", "sum"),
        above_mean=("above_u", "sum")).reset_index()
    assert not ((san.above_e | san.above_u) & ~san.per_seat).any()
    summ.to_csv(OUT / "sanity_assertions.csv", index=False)

    occ = df[(df.setting == "O_egal")].assign(zero=lambda t: 4 - t.n_elig)
    occ.groupby(["scheme", "condition"]).zero.sum().reset_index().to_csv(OUT / "zero_preference_occupants.csv", index=False)
    wz = weak[weak.setting == "O_egal"].assign(zero=lambda t: 4 - t.n_elig)
    print("zero-preference occupants:", int(occ.zero.sum()), "; with weak groups removed:", int(wz.zero.sum()))
    df[df.setting == "O_egal"].groupby(["scheme", "condition"]).n_settings.describe().to_csv(OUT / "oracle_tie_sizes_O_egal.csv")
    df[df.setting == "O_util"].groupby(["scheme", "condition"]).n_settings.describe().to_csv(OUT / "oracle_tie_sizes_O_util.csv")

    c = T.Cells(df)
    m = T.metrics_table(c, ["own", "reference"])
    m.to_csv(OUT / "metrics.csv", index=False)
    con = T.contrasts_table(c, ["own", "reference"])
    con.to_csv(OUT / "contrasts.csv", index=False)
    T.mechanical_share(c, "own").to_csv(OUT / "mechanical_share.csv", index=False)
    T.decomposition(df, ["own", "reference"]).to_csv(OUT / "decomposition.csv", index=False)
    T.sentence_check(df).to_csv(OUT / "discussion_sentence_check.csv", index=False)
    T.verdicts(con).to_csv(OUT / "reading_by_cell.csv", index=False)
    agr = T.agreement(un)
    agr.to_csv(OUT / "final_vs_b1_agreement.csv", index=False)
    reproduce(m, agr)

    key = [("final", "B1"), ("final", "O_egal"), ("final", "O_util"), ("single", "B1")]
    km = ["lone_reflect", "common_reflect", "egalitarian", "utilitarian", "common_minus_lone", "md_lone_minus_none"]
    T.contrasts_table(T.Cells(weak), ["own_no_weak"], key, km).to_csv(OUT / "sensitivity_no_weak_groups.csv", index=False)
    w = T.Cells(df[df.condition.isin(["C0"] + B.STUDY1)], weighted=True)
    w.a = {k: v for k, v in w.a.items() if k[1] in ["C0"] + B.STUDY1}
    orig = T.CONDS
    T.CONDS = ["C0"] + B.STUDY1
    T.contrasts_table(w, ["own"], key, km).to_csv(OUT / "sensitivity_quota_weighted.csv", index=False)
    T.CONDS = orig

    T.voicing(pd.DataFrame(B.voicing_units(d))).to_csv(OUT / "voicing_holder_level.csv", index=False)
    voiced_reflection.main(d)
    figures.main(OUT)
    report.main(OUT)


if __name__ == "__main__":
    main()
