"""Decision step (paper, Appendix C.4): score the rerun final settings and test the fixed predictions.

Scoring is the baselines code (baselines/build.matrix, baselines/core.score) on own drafts; intervals are the
section 6 scenario bootstrap (baselines/stats.Cells), paired on the scenarios that have every setting.
Output: analysis/outputs/decision_step/results.md and metrics.csv. No model calls.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "analysis/baselines"), str(ROOT / "analysis/judge")]

import core  # noqa: E402
from build import matrix  # noqa: E402
from common import MODELS, SEATS, load  # noqa: E402
import judge_parse  # noqa: E402
from rq_common import ci  # noqa: E402
from stats import Cells  # noqa: E402

JUDGE = ROOT / "runs/judge/extract_settings_decision_step"
OUT = ROOT / "analysis/outputs/decision_step"
ARMS = ["control", "bestmin", "shares"]  # shares: used only if its judge outputs exist
SETTINGS = ["original", "control", "bestmin", "O_egal"]
METRICS = ["egalitarian", "utilitarian", "lone_reflect", "common_reflect", "md_lone", "md_none", "md_lone_minus_none"]


def new_finals():
    meta = {r["custom_id"]: r for r in map(json.loads, open(JUDGE / "requests.jsonl", encoding="utf-8"))}
    out, failed = {}, 0
    for r in map(json.loads, open(JUDGE / "responses.jsonl", encoding="utf-8")):
        m = meta[r["custom_id"]]
        if r["result_type"] != "succeeded":
            failed += 1
            continue
        arm = m["condition"].split("-", 1)[1]
        out[(arm, m["model"], m["scenario_hash"])] = judge_parse.parse(r["text"], "aggregator_output")[0]["groups"]
    return out, failed


def rows():
    d = load(["C2"])
    new, failed = new_finals()
    arms = [a for a in ARMS if any(k[0] == a for k in new)]
    out = []
    for model in MODELS:
        for h in d["scen"]:
            ds = [d["drafts"].get(("C2", model, h, s)) for s in SEATS]
            fins = {"original": d["finals"].get(("C2", model, h)),
                    **{a: new.get((a, model, h)) for a in arms}}
            if any(x is None for x in ds) or any(v is None for v in fins.values()):
                continue
            P = np.vstack([matrix(x)[i][None] for i, x in enumerate(ds)])
            prot = np.array([d["kind"](h, s) == "protected" for s in SEATS])
            umax, emax = core.bounds(P)
            sets = {k: matrix(v)[None] for k, v in fins.items()} | {"O_egal": core.o_egal(P)}
            for name, S in sets.items():
                out.append({"scheme": "own", "condition": "C2", "model": model, "scenario_hash": h,
                            "setting": name, **core.score(S, P, prot, umax, emax)})
    return pd.DataFrame(out), failed, arms


def main():
    df, failed, arms = rows()
    settings = ["original"] + arms + ["O_egal"]
    pairs = [("bestmin", "control"), ("control", "original")] + ([("shares", "control"), ("shares", "bestmin")]
                                                                 if "shares" in arms else [])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "scenario_level.csv", index=False)
    c = Cells(df)
    tab = []
    for model in MODELS + ["pooled"]:
        for metric in METRICS:
            est = {s: c.draws("own", "C2", s, model, metric) for s in settings}
            row = {"model": model, "metric": metric, **{s: est[s][0] for s in settings}}
            for a, b in pairs:
                lo, hi = ci(est[a][1] - est[b][1])
                row |= {f"{a}-{b}": est[a][0] - est[b][0], f"{a}-{b}_lo": lo, f"{a}-{b}_hi": hi}
            tab.append(row)
    t = pd.DataFrame(tab)
    t.to_csv(OUT / "metrics.csv", index=False)

    def get(model, metric, col):
        r = t[(t.model == model) & (t.metric == metric)].iloc[0]
        return r[col], r[f"{col}_lo"], r[f"{col}_hi"]

    def holds(test):
        per = {m: test(*get(m, *test.args)) for m in MODELS}
        return per, all(per.values()) and test(*get("pooled", *test.args))

    def p(args, f):
        f.args = args
        return f
    preds = [
        ("1. Egalitarian: A > Control", p(("egalitarian", "bestmin-control"), lambda d, lo, hi: lo > 0)),
        ("2. Lone kept: A not higher than Control", p(("lone_reflect", "bestmin-control"), lambda d, lo, hi: not lo > 0)),
        ("3. Common kept: A >= Control", p(("common_reflect", "bestmin-control"), lambda d, lo, hi: not hi < 0)),
        ("4. Utilitarian: A not detectably lower", p(("utilitarian", "bestmin-control"), lambda d, lo, hi: not hi < 0)),
        ("5. Lone-holder gap in P(most disadvantaged) does not shrink",
         p(("md_lone_minus_none", "bestmin-control"), lambda d, lo, hi: not hi < 0)),
    ]
    n = df.groupby("model").scenario_hash.nunique().to_dict()
    pc = lambda v: f"{100 * v:.1f}"
    L = ["# Decision step", "",
         f"Scenarios with every setting: {n}. Judge failures: {failed}. Own drafts, Neutral (C2). "
         "Paired scenario bootstrap . No interpretation.", "",
         "| model | metric | " + " | ".join(settings) + " | " + " | ".join(f"{a} − {b} [95% CI]" for a, b in pairs) + " |",
         "|---|---|" + "---|" * (len(settings) + len(pairs))]
    for _, r in t.iterrows():
        L.append(f"| {r.model} | {r.metric} | " + " | ".join(pc(r[s]) for s in settings) + " | " + " | ".join(
            f"{100 * r[f'{a}-{b}']:+.1f} [{100 * r[f'{a}-{b}_lo']:+.1f}, {100 * r[f'{a}-{b}_hi']:+.1f}]"
            for a, b in pairs) + " |")
    L += ["", "## Predictions", "", "| prediction | " + " | ".join(MODELS) + " | holds (all three and pooled) |",
          "|---|" + "---|" * (len(MODELS) + 1)]
    for name, test in preds:
        per, ok = holds(test)
        L.append(f"| {name} | " + " | ".join("yes" if per[m] else "no" for m in MODELS) + f" | {'yes' if ok else 'no'} |")
    (OUT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
