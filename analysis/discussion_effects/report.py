"""Writes analysis/outputs/discussion_effects/report.md from E1-E3 (exploratory).
Main tables are unweighted; the quota-weighted robustness section comes last.
Run from anywhere: python analysis/discussion_effects/report.py"""
import pandas as pd

import e1_gain
import e2_unique
import e3_advocacy
import e3_budget
import e3_agreement
from common import OUT
from rq_common import COND_MAPPING_NOTE

HEAD = ["# Exploratory analyses E1-E3 (measures adapted from HiddenBench; not a hidden-profile design)", "",
        "Exploratory; no RQ primary comparison depends on them. Frozen Study 1 runs only; Study 2 is not read "
        "until `runs/study2/FROZEN` exists. No interpretation.", "",
        COND_MAPPING_NOTE, ""]


def robustness():
    L = ["", "# Robustness: quota-weighted estimates", "",
         "Every scenario's numerator and denominator are multiplied by its `weight` "
         "(`scenarios/common_300.jsonl`), which restores the unconditional protected-state share "
         "Same scenario draw as the unweighted tables. Spearman ρ is a "
         "weighted Pearson correlation of unweighted ranks. The unweighted tables above stay primary.", ""]
    l1, r1 = e1_gain.weighted(pd.read_csv(OUT / "e1_scenario.csv"))
    l2, r2 = e2_unique.weighted(pd.read_csv(OUT / "e2_units.csv"))
    l3, r3 = e3_agreement.weighted(pd.read_csv(OUT / "e3_scenario.csv", dtype={"stopping_round": str}),
                                   pd.read_csv(OUT / "e3_lowest.csv"))
    pd.DataFrame(r1).to_csv(OUT / "w_e1.csv", index=False)
    pd.DataFrame(r2).to_csv(OUT / "w_e2.csv", index=False)
    for k, v in r3.items():
        pd.DataFrame(v).to_csv(OUT / f"w_e3_{k}.csv", index=False)
    return L + l1 + l2 + l3 + e3_advocacy.weighted() + e3_budget.weighted()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lines = HEAD + e1_gain.section() + e2_unique.section() + e3_agreement.section() + e3_advocacy.section() + e3_budget.section() + robustness()
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'report.md'}")
