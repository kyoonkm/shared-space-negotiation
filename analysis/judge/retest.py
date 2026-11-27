"""Judge test-retest: judge-vs-judge agreement and Cohen's kappa between the
two independent judgings of the same 150 turns, per field and per modality group. No API calls.
Per-turn outputs are never printed.

  python analysis/judge/retest.py   ->  analysis/outputs/judge/retest_summary.md (+ csv)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_parse  # noqa: E402
from judge_inputs import GROUPS, ROOT  # noqa: E402
from kappa import YES_NO, boot_ci, kappa  # noqa: E402

A = ROOT / "runs/judge/extract_settings_v5"
B = ROOT / "runs/judge/extract_settings_retest150_v5"
OUT = ROOT / "analysis/outputs/judge"


def read(folder):
    return judge_parse.read(folder / "sealed_hand150.jsonl", folder / "requests.jsonl")


def units():
    a, b = read(A), read(B)
    b = {k[: -len("_retest")] if k.endswith("_retest") else k: v for k, v in b.items()}
    shared = sorted(set(a) & set(b))
    rows = []
    for cid in shared:
        for g in GROUPS:
            rows.append({"turn_id": cid, "field": g, "kind": "state",
                         "human": a[cid]["groups"][g]["state"], "judge": b[cid]["groups"][g]["state"]})
        for f in YES_NO:
            rows.append({"turn_id": cid, "field": f, "kind": "yes_no",
                         "human": str(a[cid].get(f, "")).lower(), "judge": str(b[cid].get(f, "")).lower()})
    return pd.DataFrame(rows), len(shared), len(a), len(b)


def section():
    d, n_shared, n_a, n_b = units()
    rows = []

    def line(name, sub):
        lo, hi = boot_ci(sub, "x")
        rows.append({"measure": name, "n_turns": sub.turn_id.nunique(), "n_units": len(sub),
                     "agreement": (sub.human == sub.judge).mean(), "kappa": kappa(sub.human, sub.judge),
                     "ci_lo": lo, "ci_hi": hi})

    line("state (9 groups, pooled)", d[d.kind == "state"])
    for f in YES_NO:
        line(f, d[d.field == f])
    for g in GROUPS:
        line(f"state: {g}", d[d.field == g])
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "retest_kappa.csv", index=False)
    L = ["# Judge test-retest (v5)", "",
         f"Two independent judgings of the same turns: `{A.name}/sealed_hand150.jsonl` and "
         f"`{B.name}/sealed_hand150.jsonl` ({n_a} and {n_b} results, {n_shared} matched by custom_id). "
         "Same unit definition as the human validation: one modality group per turn for the state fields, "
         "one unit per turn for the yes/no fields. CI: cluster bootstrap over turns. This measures judge "
         "stability, not accuracy; `validation_summary.md` stays the validation.", "",
         "| measure | turns | units | agreement | kappa [95% CI] |", "|---|---|---|---|---|"]
    for _, r in t.iterrows():
        k = "–" if np.isnan(r.kappa) else f"{r.kappa:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]"
        L.append(f"| {r.measure} | {r.n_turns} | {r.n_units} | {r.agreement:.1%} | {k} |")
    L.append("")
    (OUT / "retest_summary.md").write_text("\n".join(L), encoding="utf-8")
    return ["", "# " + L[0].lstrip("# ")] + L[1:]


def main():
    print("\n".join(section()))


if __name__ == "__main__":
    main()
