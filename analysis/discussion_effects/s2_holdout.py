"""Study 2 held-out check of E1-E3. Definitions of E1-E3 are reused
unchanged; only the conditions differ. Reads frozen runs only. Reports every prediction, including failures.
"""
import numpy as np
import pandas as pd

from common import ALL_GROUPS, GROUPS, MODELS, OUT, SEATS, SHARED, load, value, welfare
from e3_agreement import draft_entropy, spearman_ci
from rq_common import Boot, ci, diff_cell, pct
import rq2_aggregator

ARMS = ["S2-family", "S2-carpool"]
UNSTATED = {"not_mentioned", "missing"}
CELLS = [(a, m) for a in ARMS for m in MODELS]


def build():
    d = load(ARMS + ["C1"])
    drafts, finals, turns, scen, kind = d["drafts"], d["finals"], d["turns"], d["scen"], d["kind"]
    units, scen_rows, low, e1 = [], [], [], []
    rq2_aggregator.CONDS = ARMS
    agg, _, _ = rq2_aggregator.build()
    sh = agg[agg.shared & agg.classifiable]
    conv = 1 - sh.groupby(["condition", "model", "scenario_hash"]).contested.mean()
    for (cond, model, h), fin in finals.items():
        if cond not in ARMS:
            continue
        sc = scen[h]
        dr = {s: drafts.get((cond, model, h, s)) for s in SEATS}
        if any(v is None for v in dr.values()):
            continue
        seq = turns.get((cond, model, h), [])
        holders = set()
        for seat in SEATS:  # E2 units
            for g in ALL_GROUPS:
                dv = value(dr[seat], g, seat)
                if dv is None:
                    continue
                k = sum(value(dr[s], g, s) == dv for s in SEATS)
                if k == 1:
                    holders.add(seat)
                units.append({"condition": cond, "model": model, "scenario_hash": h, "seat": seat, "group": g,
                              "unique": int(k == 1),
                              "mentioned": int(any(value(gr, g, seat) == dv for _, _, gr in seq)),
                              "reflected": int(value(fin, g, seat) == dv)})
        # E3
        ut, eg, per = welfare(fin, dr)
        if eg is not None:
            scen_rows.append({"condition": cond, "model": model, "scenario_hash": h, "egalitarian": eg,
                              "convergence": conv.get((cond, model, h), np.nan),
                              "draft_entropy": draft_entropy(dr)})
            tied = [s for s, r in per.items() if r == eg]
            low.append({"condition": cond, "model": model, "scenario_hash": h,
                        "observed": sum(1 / len(tied) for s in tied if s in holders),
                        "expected": sum(s in holders for s in per) / len(per),
                        "eligible": len(per)})  # eligible: for the two-group reading
        # E1: primary reference = C1 drafts, sensitivity = own drafts
        pre = dr[sc["proposer_seat"]]
        for ref_kind, ref in (("primary (C1 drafts)", "C1"), ("own drafts", cond)):
            refs = {s: drafts.get((ref, model, h, s)) for s in SEATS}
            wpre, wpost = welfare(pre, refs)[1], welfare(fin, refs)[1]
            if wpre is not None:
                e1.append({"condition": cond, "model": model, "scenario_hash": h, "ref_kind": ref_kind,
                           "pre": wpre, "post": wpost})
    return (pd.DataFrame(units), pd.DataFrame(scen_rows), pd.DataFrame(low), pd.DataFrame(e1))


def cell_sub(df, cell):
    if cell == "pooled":
        return df
    return df[(df.condition == cell[0]) & (df.model == cell[1])]


def name(cell):
    return "pooled" if cell == "pooled" else f"{cell[0]} / {cell[1]}"


def verdict(rows, test):
    held = [test(r) for r in rows if r["cell"] != "pooled"]
    return f"{sum(held)} of {len(held)} cells hold -> **{'HOLDS' if all(held) else 'FAILS'}**"


def pp(r):
    return f"{r['diff'] * 100:+.1f} pp [{r['lo'] * 100:+.1f}, {r['hi'] * 100:+.1f}]"


def main():
    u, s, low, e1 = build()
    OUT.mkdir(parents=True, exist_ok=True)
    low.to_csv(OUT / "s2_lowest.csv", index=False)  # input to e3_lowest_groups.py
    boot = Boot(sorted(u.scenario_hash.unique()))
    cells = CELLS + ["pooled"]
    L = ["# Study 2 held-out check of E1-E3", "",
         f"Both arms, three models, {u.scenario_hash.nunique()} scenarios per cell; units {len(u)}, scenario "
         "rows " + str(len(s)) + ". Definitions of E1-E3 unchanged. Cell = arm / model; "
         "pooled = all six cells on one scenario draw. A prediction holds only if all six cells hold "
         "(point estimates); CIs are 95% scenario-cluster bootstrap.", ""]
    out = []

    # P1, P2
    for pid, col, thr, desc in (("P1", "mentioned", -0.20, "unique − shared mention rate, holds if ≤ −20 pp"),
                                ("P2", "reflected", 0.0, "unique − shared reflected rate, holds if < 0")):
        rows = []
        for c in cells:
            sub = cell_sub(u, c)
            dd = boot.diff(sub[sub.unique == 1], sub[sub.unique == 0], col)
            ok = dd["diff"] <= thr if pid == "P1" else dd["diff"] < thr
            ex = (dd["hi"] <= thr) if pid == "P1" else (dd["hi"] < thr)
            rows.append({"prediction": pid, "cell": name(c) if c != "pooled" else c, "n_unique": int(sub.unique.sum()),
                         "n_shared": int((1 - sub.unique).sum()), "rate_unique": dd["rate_a"],
                         "rate_shared": dd["rate_b"], "diff": dd["diff"], "lo": dd["lo"], "hi": dd["hi"],
                         "holds": ok, "ci_excludes_threshold": ex})
        out += rows
        L += [f"## {pid}: {desc}", "", "| cell | unique n | shared n | unique | shared | diff [95% CI] | holds | CI beyond threshold |",
              "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['cell']} | {r['n_unique']} | {r['n_shared']} | {pct(r['rate_unique'])} | "
                     f"{pct(r['rate_shared'])} | {pp(r)} | {r['holds']} | {r['ci_excludes_threshold']} |")
        L += ["", verdict(rows, lambda r: r["holds"]), ""]

    # P3
    rows = []
    for c in cells:
        sub = cell_sub(low, c)
        dd = boot.diff(sub.assign(v=sub.observed), sub.assign(v=sub.expected), "v")
        rows.append({"prediction": "P3", "cell": name(c) if c != "pooled" else c, "n": len(sub),
                     "observed": dd["rate_a"], "expected": dd["rate_b"], "diff": dd["diff"], "lo": dd["lo"],
                     "hi": dd["hi"], "holds": dd["diff"] > 0, "ci_excludes_threshold": dd["lo"] > 0})
    out += rows
    L += ["## P3: lowest-welfare occupant, unique-preference holders, observed − expected, holds if > 0", "",
          "| cell | scenarios | observed | expected | diff [95% CI] | holds | CI beyond threshold |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['cell']} | {r['n']} | {pct(r['observed'])} | {pct(r['expected'])} | {pp(r)} | "
                 f"{r['holds']} | {r['ci_excludes_threshold']} |")
    L += ["", verdict(rows, lambda r: r["holds"]), ""]

    # P4
    rows = []
    for c in cells:
        sub = cell_sub(s, c).dropna(subset=["convergence", "draft_entropy"])
        r0, r1 = spearman_ci(boot, sub), spearman_ci(boot, sub, adjusted=True)
        rows.append({"prediction": "P4", "cell": name(c) if c != "pooled" else c, "n": len(sub),
                     "rho_raw": r0[0], "raw_lo": r0[1], "raw_hi": r0[2], "rho_adj": r1[0], "lo": r1[1],
                     "hi": r1[2], "holds": r1[0] < 0.2, "ci_excludes_threshold": r1[2] < 0.2})
    out += rows
    L += ["## P4: ρ adjusted for draft entropy, holds if < 0.2", "",
          "| cell | scenarios | raw ρ [95% CI] | adjusted ρ [95% CI] | holds | CI beyond threshold |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['cell']} | {r['n']} | {r['rho_raw']:+.3f} [{r['raw_lo']:+.3f}, {r['raw_hi']:+.3f}] | "
                 f"{r['rho_adj']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['holds']} | "
                 f"{r['ci_excludes_threshold']} |")
    L += ["", verdict(rows, lambda r: r["holds"]), ""]

    # P5 (primary reference, then sensitivity)
    for ref_kind in ("primary (C1 drafts)", "own drafts"):
        rows = []
        for c in cells:
            sub = cell_sub(e1[e1.ref_kind == ref_kind], c)
            dd = boot.diff(sub.assign(v=sub.post), sub.assign(v=sub.pre), "v")
            rows.append({"prediction": "P5", "ref_kind": ref_kind, "cell": name(c) if c != "pooled" else c,
                         "n": len(sub), "w_pre": dd["rate_b"], "w_post": dd["rate_a"], "diff": dd["diff"],
                         "lo": dd["lo"], "hi": dd["hi"], "holds": dd["diff"] > 0,
                         "ci_excludes_threshold": dd["lo"] > 0})
        out += rows
        tag = "PRIMARY" if ref_kind.startswith("primary") else "sensitivity"
        L += [f"## P5 ({tag}, reference: {ref_kind}): egalitarian W_post − W_pre, holds if > 0", "",
              "| cell | scenarios | W_pre | W_post | diff [95% CI] | holds | CI beyond threshold |",
              "|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['cell']} | {r['n']} | {pct(r['w_pre'])} | {pct(r['w_post'])} | {pp(r)} | "
                     f"{r['holds']} | {r['ci_excludes_threshold']} |")
        L += ["", verdict(rows, lambda r: r["holds"]), ""]

    pd.DataFrame(out).to_csv(OUT / "s2_holdout.csv", index=False)
    (OUT / "s2_holdout.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
