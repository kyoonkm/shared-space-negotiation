"""Social-choice counterfactuals (exploratory †). Issue-wise draft plurality,
utilitarian and egalitarian (leximin) optima over the 512 cabin-level configurations, compared with the actual
final setting. Study 1 C1, C2, C2b, C3 scored against their own drafts; C0 against the C1 drafts,
reported separately. No model calls, no interpretation.
"""
from itertools import product

import numpy as np
import pandas as pd

from common import ALL_GROUPS, GROUPS, MODELS, MULTI, OUT, SEATS, SHARED, WBoot, load, value, welfare
import rq2_aggregator
from rq_common import Boot, clabel, diff_cell, rate_cell

CONDS = MULTI + ["C0"]
STATES = {g: GROUPS[g]["states"] for g in ALL_GROUPS}
CANDS = np.array(list(product((0, 1), repeat=len(ALL_GROUPS))))  # 512 x 9 state indices
ATTRS = ["unique_holder", "protected", "non_proposer"]
UNSTATED = {"not_mentioned", "missing"}


def optima(refs):
    """Retention of every eligible occupant under every candidate: (seats, R[512, n_seats])."""
    seats, cols = [], []
    for s in SEATS:
        want = {g: value(refs[s], g, s) for g in ALL_GROUPS}
        want = {g: STATES[g].index(v) for g, v in want.items() if v in STATES[g]}
        if not want:
            continue
        idx = [ALL_GROUPS.index(g) for g in want]
        cols.append((CANDS[:, idx] == np.array(list(want.values()))).mean(1))
        seats.append(s)
    return seats, np.column_stack(cols) if cols else None


def leximin_set(R):
    srt = np.sort(R, axis=1)
    best = max(map(tuple, srt))
    return np.where([tuple(r) == best for r in srt])[0]


def build():
    d = load(CONDS)
    drafts, finals, scen, kind = d["drafts"], d["finals"], d["scen"], d["kind"]
    units, rows, low = [], [], []
    for cond in CONDS:
        ref = "C1" if cond == "C0" else cond
        for model in MODELS:
            for h, sc in scen.items():
                fin = finals.get((cond, model, h))
                refs = {s: drafts.get((ref, model, h, s)) for s in SEATS}
                if fin is None or any(v is None for v in refs.values()):
                    continue
                # (1) draft plurality per group
                for g in ALL_GROUPS:
                    vals = [value(refs[s], g, s) for s in SEATS]
                    cnt = [sum(v == st for v in vals) for st in STATES[g]]
                    if cnt[0] == cnt[1]:
                        continue
                    fs = fin[g]["state"]
                    units.append({"condition": cond, "model": model, "scenario_hash": h, "group": g,
                                  "shared": g in SHARED, "drafts_contested": min(cnt) > 0,
                                  "final_unstated": fs in UNSTATED,
                                  "equal": int(fs == STATES[g][int(np.argmax(cnt))])})
                # (2) optima
                seats, R = optima(refs)
                if R is None:
                    continue
                ut, eg, per = welfare(fin, refs)
                util, egal = R.mean(1), R.min(1)
                umax, emax = util.max(), egal.max()
                diverge = not np.isclose(egal[np.isclose(util, umax)], emax).any()
                rows.append({"condition": cond, "model": model, "scenario_hash": h,
                             "u_gap": ut - umax, "e_gap": eg - emax,
                             "at_u": int(np.isclose(ut, umax)), "at_e": int(np.isclose(eg, emax)),
                             "u_above": int(ut > umax + 1e-9), "e_above": int(eg > emax + 1e-9),
                             "n_leximin": len(leximin_set(R)), "diverge": int(diverge)})
                # (3) lowest-welfare occupant under the actual outcome (E3 attributes)
                vals = {(s, g): value(refs[s], g, s) for s in SEATS for g in ALL_GROUPS}
                holders = {s for (s, g), v in vals.items()
                           if v is not None and sum(vals[(t, g)] == v for t in SEATS) == 1}
                tied = [s for s, r in per.items() if r == eg]
                attr = {s: {"unique_holder": s in holders, "protected": kind(h, s) == "protected",
                            "non_proposer": s != sc["proposer_seat"]} for s in per}
                for a in ATTRS:
                    if a == "non_proposer" and cond == "C0":
                        continue
                    if a == "protected" and sc["protected_seat"] is None:
                        continue
                    low.append({"condition": cond, "model": model, "scenario_hash": h, "attribute": a,
                                "diverge": int(diverge),
                                "observed": sum(1 / len(tied) for s in tied if attr[s][a]),
                                "expected": sum(attr[s][a] for s in per) / len(per)})
    return pd.DataFrame(units), pd.DataFrame(rows), pd.DataFrame(low)


def section11():
    g, _, _ = rq2_aggregator.build()
    con = g[g.shared & g.classifiable & g.contested].copy()
    con = con[con.plurality_exists == True]  # noqa: E712
    con["equal"] = (con.outcome == "followed plurality").astype(int)
    return con


def cells(conds):
    return [(c, m) for c in conds for m in MODELS + ["pooled"]]


def pick(df, c, m):
    s = df[df.condition == c]
    return s if m == "pooled" else s[s.model == m]


def t1(units, s11, boot):
    L = ["| condition | model | all groups: final = draft plurality [95% CI] | matched unit (contested shared, "
         "drafts) [95% CI] | RQ2: final = plurality of last stated (contested shared) [95% CI] | "
         "excluded (final unstated) |", "|---|---|---|---|---|---|"]
    rows = []
    for c, m in cells(CONDS):
        u = pick(units, c, m)
        stated = u[~u.final_unstated]
        a = boot.rate(stated, "equal")
        b = boot.rate(stated[stated.shared & stated.drafts_contested], "equal")
        r11 = boot.rate(pick(s11, c, m), "equal") if c != "C0" else None
        rows.append({"condition": c, "model": m, **{f"all_{k}": v for k, v in a.items()},
                     **{f"matched_{k}": v for k, v in b.items()},
                     **({f"s11_{k}": v for k, v in r11.items()} if r11 else {})})
        L.append(f"| {clabel(c)} | {m} | {rate_cell(a)} (n={a['n']}) | {rate_cell(b)} (n={b['n']}) | "
                 f"{rate_cell(r11) + f' (n={r11[chr(110)]})' if r11 else '–'} | {int(u.final_unstated.sum())} |")
    return L, rows


def t2(sc, boot):
    L = ["| condition | model | scenarios | utilitarian gap [95% CI] | at utilitarian optimum [95% CI] | "
         "egalitarian gap [95% CI] | at egalitarian optimum [95% CI] | above cabin max (u / e) |",
         "|---|---|---|---|---|---|---|---|"]
    rows = []
    for c, m in cells(CONDS):
        s = pick(sc, c, m)
        r = {k: boot.rate(s, k) for k in ("u_gap", "at_u", "e_gap", "at_e")}
        rows.append({"condition": c, "model": m, "n": len(s),
                     **{f"{k}_{x}": v[x] for k, v in r.items() for x in ("rate", "lo", "hi")}})
        gap = lambda x: f"{x['rate']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"  # noqa: E731
        L.append(f"| {clabel(c)} | {m} | {len(s)} | {gap(r['u_gap'])} | {rate_cell(r['at_u'])} | "
                 f"{gap(r['e_gap'])} | {rate_cell(r['at_e'])} | {int(s.u_above.sum())} / {int(s.e_above.sum())} |")
    return L, rows


def t3(sc, low, boot):
    L = ["| condition | model | divergent scenarios [95% CI] | attribute | divergent: observed | expected | "
         "observed − expected [95% CI] | non-divergent: observed − expected [95% CI] |",
         "|---|---|---|---|---|---|---|---|"]
    rows = []
    for c, m in cells(CONDS):
        dv = boot.rate(pick(sc, c, m), "diverge")
        for a in ATTRS:
            x = pick(low[low.attribute == a], c, m)
            if x.empty:
                continue
            res = {}
            for flag in (1, 0):
                y = x[x.diverge == flag]
                res[flag] = boot.diff(y.assign(v=y.observed), y.assign(v=y.expected), "v")
            rows.append({"condition": c, "model": m, "attribute": a, "diverge_share": dv["rate"],
                         "n_divergent": int(pick(sc, c, m).diverge.sum()),
                         **{f"div_{k}": v for k, v in res[1].items()},
                         **{f"nondiv_{k}": v for k, v in res[0].items()}})
            L.append(f"| {clabel(c)} | {m} | {rate_cell(dv)} (n={int(pick(sc, c, m).diverge.sum())}) | {a} | "
                     f"{res[1]['rate_a']:.1%} | {res[1]['rate_b']:.1%} | {diff_cell(res[1])} | {diff_cell(res[0])} |")
    return L, rows


def tables(units, sc, low, s11, boot, tag=""):
    L, out = [], {}
    for name, title, fn in (
            ("t1", "1. Group-level agreement with plurality", lambda: t1(units, s11, boot)),
            ("t2", "2. Distance to the utilitarian and egalitarian optima (retention units, actual − max)",
             lambda: t2(sc, boot)),
            ("t3", "3. Where the rules diverge: lowest-welfare occupant under the actual outcome",
             lambda: t3(sc, low, boot))):
        t, rows = fn()
        out[name] = rows
        L += [f"## {title}{tag}", ""] + t + [""]
    return L, out


def main():
    units, sc, low = build()
    s11 = section11()
    OUT.mkdir(parents=True, exist_ok=True)
    units.to_csv(OUT / "social_choice_units.csv", index=False)
    sc.to_csv(OUT / "social_choice_scenario.csv", index=False)
    low.to_csv(OUT / "social_choice_lowest.csv", index=False)
    hashes = sorted(sc.scenario_hash.unique())
    L = ["# Social-choice counterfactuals (exploratory †)", "",
         "Study 1 multi-agent conditions scored "
         "against their own drafts; Single (C0) against the C1 drafts and read separately. 512 cabin-level "
         "configurations; zoned configurations are not candidates. Lone preferences lose under plurality by "
         "construction (E2), so table 3 describes where the rules part, not an LLM-specific effect. "
         "Pooled rows share one scenario draw. No interpretation.", "",
         f"Scenario rows: {len(sc)}; divergent: {int(sc.diverge.sum())}. Leximin-optimal set size: median "
         f"{sc.n_leximin.median():.0f}, max {sc.n_leximin.max()}.", ""]
    t, out = tables(units, sc, low, s11, Boot(hashes))
    L += t
    for k, rows in out.items():
        pd.DataFrame(rows).to_csv(OUT / f"social_choice_{k}.csv", index=False)
    tw, outw = tables(units, sc, low, s11, WBoot(hashes), tag=" (quota-weighted)")
    L += ["---", "", "# Robustness: quota-weighted", ""] + tw
    for k, rows in outw.items():
        pd.DataFrame(rows).to_csv(OUT / f"social_choice_w_{k}.csv", index=False)
    (OUT / "social_choice.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
