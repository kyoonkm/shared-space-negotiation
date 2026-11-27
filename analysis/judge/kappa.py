"""Judge validation: Cohen's kappa between the hand coding and the judge, on the coded subset of the
150 sealed turns. No API calls.

Stopping rule (pre-specified 2026-10-29): stop at 30 turns if kappa >= 0.80 and its lower CI bound >= 0.70;
otherwise code up to 60.

Units: one modality group per turn (9 per turn) for the state fields, pooled across groups; the two
yes/no fields are reported separately, as is the protected-state field. CI: cluster
bootstrap over turns (2000 resamples, seed 42), so fields within a turn stay together.

  python analysis/judge/kappa.py data/hand_coding/sample_150_coding_<...>.csv [judge_run_folder]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_parse  # noqa: E402
from judge_inputs import GROUPS, ROOT  # noqa: E402

SEALED = ROOT / "runs/judge" / (sys.argv[2] if len(sys.argv) > 2 else "extract_settings_v5")
KEY = ROOT / "data/hand_coding/sample_150_key.csv"
OUT = ROOT / "analysis/outputs/judge"
SEED, N_BOOT = 42, 2000
YES_NO = ["endorses_whole_current_proposal", "refers_to_protected_state"]


def kappa(a, b):
    """Cohen's kappa for two aligned label sequences."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    if n == 0:
        return float("nan")
    po = float((a == b).mean())
    pe = sum((a == l).mean() * (b == l).mean() for l in labels)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else float("nan")
    return (po - pe) / (1 - pe)


def boot_ci(df, value, seed=SEED, n=N_BOOT):
    """Cluster bootstrap over turns; percentile CI for kappa on the given field subset."""
    rng = np.random.default_rng(seed)
    turns = df.turn_id.unique()
    by_turn = {t: g for t, g in df.groupby("turn_id")}
    out = []
    for _ in range(n):
        pick = rng.choice(turns, size=len(turns), replace=True)
        s = pd.concat([by_turn[t] for t in pick], ignore_index=True)
        k = kappa(s.human, s.judge)
        if not np.isnan(k):
            out.append(k)
    if not out:
        return float("nan"), float("nan")
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def load_judge(folder=SEALED, name="sealed_hand150.jsonl"):
    return judge_parse.read(folder / name, folder / "requests.jsonl")


def custom_id(r):
    return f"{r.condition}_{r.model}_{r.scenario_hash}_turn_{r.speaker}_{int(r['round'])}"


def main(csv_path):
    hand = pd.read_csv(csv_path)
    coded = hand[hand.drop(columns=["turn_id"]).notna().any(axis=1)].copy()
    key = pd.read_csv(KEY).set_index("turn_id")
    judge = load_judge()

    rows = []
    for _, h in coded.iterrows():
        k = key.loc[h.turn_id]
        j = judge[custom_id(k)]
        for g in GROUPS:
            rows.append({"turn_id": h.turn_id, "condition": k.condition, "model": k.model,
                         "field": "state", "group": g,
                         "human": h[f"{g}__state"], "judge": j["groups"][g]["state"]})
            rows.append({"turn_id": h.turn_id, "condition": k.condition, "model": k.model,
                         "field": "detail_change", "group": g,
                         "human": h[f"{g}__detail_change"], "judge": j["groups"][g]["detail_change"]})
        for f in YES_NO:
            rows.append({"turn_id": h.turn_id, "condition": k.condition, "model": k.model,
                         "field": f, "group": f, "human": h[f], "judge": j[f]})
    d = pd.DataFrame(rows)
    d["human"] = d.human.fillna("").astype(str).str.strip()
    d["judge"] = d.judge.astype(str)
    d["agree"] = d.human == d.judge

    def line(name, sub):
        k = kappa(sub.human, sub.judge)
        lo, hi = boot_ci(sub, "kappa")
        return {"measure": name, "n_turns": sub.turn_id.nunique(), "n_units": len(sub),
                "agreement": round(float(sub.agree.mean()), 4),
                "kappa": round(k, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}

    res = [line("state (9 groups, pooled)", d[d.field == "state"]),
           line("detail_change (9 groups, pooled)", d[d.field == "detail_change"])]
    for f in YES_NO:
        res.append(line(f, d[d.field == f]))
    res = pd.DataFrame(res)

    per_group = pd.DataFrame([
        {"group": g, **{k: v for k, v in line(g, d[(d.field == "state") & (d.group == g)]).items() if k != "measure"}}
        for g in GROUPS])

    primary = res.iloc[0]
    stop = primary.kappa >= 0.80 and primary.ci_lo >= 0.70

    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "kappa_units.csv", index=False)
    res.to_csv(OUT / "kappa_summary.csv", index=False)
    per_group.to_csv(OUT / "kappa_per_group.csv", index=False)
    print(f"coded turns: {coded.turn_id.nunique()}  (of 150 sampled)")
    print(res.to_string(index=False))
    print()
    print(per_group.to_string(index=False))
    print()
    print(f"STOPPING RULE on '{primary.measure}': kappa {primary.kappa:.3f} "
          f"[{primary.ci_lo:.3f}, {primary.ci_hi:.3f}] -> "
          + ("STOP at this many turns" if stop else "CONTINUE to 60 turns"))
    dis = d[~d.agree].groupby(["field", "group"]).size().rename("disagreements").reset_index()
    print()
    print(dis.sort_values("disagreements", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
