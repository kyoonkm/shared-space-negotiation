"""Scenario-level table of every setting under every draft set. Read-only on runs/.
Scoring goes through common.value(), and the first pass cross-checks against common.welfare() and
social_choice.optima() in every scenario."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "analysis/baselines"), str(ROOT / "analysis/discussion_effects")]

from common import ALL_GROUPS, GROUPS, MODELS, SEATS, SHARED, load, value, welfare  # noqa: E402
from rq4_retention import ref_drafts  # noqa: E402
import core  # noqa: E402

STUDY1 = ["C1", "C2", "C2b", "C3"]
STUDY2 = ["S2-family", "S2-carpool"]
STATES = [GROUPS[g]["states"] for g in ALL_GROUPS]
SEPARABLE = np.array([GROUPS[g]["separable"] for g in ALL_GROUPS])
WEAK = ["climate_air_quality", "music", "volume"]
LOST_OTHERS = ["O_egal", "O_util", "B1"]


def matrix(groups):
    """Any judged text as a 4 x G matrix, read at each seat with value()."""
    M = -np.ones((4, len(ALL_GROUPS)), dtype=np.int8)
    for i, s in enumerate(SEATS):
        for j, g in enumerate(ALL_GROUPS):
            v = value(groups, g, s)
            if v in STATES[j]:
                M[i, j] = STATES[j].index(v)
    return M


def has_per_seat(groups):
    return any(groups[g]["state"] == "per_seat" for g in ALL_GROUPS)


def load_all():
    return load(["C0"] + STUDY1 + STUDY2)


def one(cond, model, h, P_ref, P_own, d, scheme, sanity):
    """Rows for one scenario. P_ref = what is scored against; P_own = what B1 is built from."""
    finals, drafts, sc = d["finals"], d["drafts"], d["scen"][h]
    prot = np.array([d["kind"](h, s) == "protected" for s in SEATS])
    umax, emax = core.bounds(P_ref)
    sets, ps = {}, {}
    if cond != "C0":
        o = drafts[(cond, model, h, sc["proposer_seat"])]
        sets["opening"], ps["opening"] = matrix(o)[None], has_per_seat(o)
        f = finals[(cond, model, h)]
        sets["final"], ps["final"] = matrix(f)[None], has_per_seat(f)
    c0 = finals[("C0", model, h)]
    sets["single"], ps["single"] = matrix(c0)[None], has_per_seat(c0)
    sets["B1"], ps["B1"] = core.b1(P_own), False
    if P_own is not P_ref:
        sets["B1_ref"], ps["B1_ref"] = core.b1(P_ref), False
    sets["O_egal"], ps["O_egal"] = core.o_egal(P_ref), False
    sets["O_util"], ps["O_util"] = core.o_util(P_ref), False
    sets["O_egal_leximin"], ps["O_egal_leximin"] = core.o_leximin(P_ref), False
    sets["B2"], sets["O_egal_zoned"] = core.b2(P_ref, SEPARABLE), core.o_egal_zoned(P_ref, SEPARABLE)
    ps["B2"], ps["O_egal_zoned"] = True, True

    rows = []
    for name, S in sets.items():
        m = core.score(S, P_ref, prot, umax, emax)
        rows.append({"scheme": scheme, "condition": cond, "model": model, "scenario_hash": h, "setting": name,
                     "has_per_seat": bool(ps[name]), "n_settings": len(S), **m})
    main = "single" if cond == "C0" else "final"
    # sanity assertions
    _, r, _ = core.rates(sets["O_egal"], P_ref)
    assert np.allclose(r.min(1), emax), (cond, model, h)
    _, r, _ = core.rates(sets["O_util"], P_ref)
    assert np.allclose(r.mean(1), umax), (cond, model, h)
    for name in ("opening", "final", "single", "B1", "B1_ref"):
        if name not in sets:
            continue
        _, r, _ = core.rates(sets[name], P_ref)
        over_e, over_u = r.min(1).max() > emax + core.TOL, r.mean(1).max() > umax + core.TOL
        if over_e or over_u:
            assert ps[name], f"cabin-wide {name} above the cabin-wide optimum: {cond} {model} {h}"
        sanity.append({"scheme": scheme, "condition": cond, "model": model, "setting": name,
                       "per_seat": bool(ps[name]), "above_e": bool(over_e), "above_u": bool(over_u)})
    assert core.rates(sets["O_egal_zoned"], P_ref)[1].min(1).min() + core.TOL >= emax
    lost = core.lost_lone(sets[main], P_ref, {k: sets[k] for k in LOST_OTHERS})
    next(x for x in rows if x["setting"] == main).update(lost)
    return rows


def contested_units(cond, model, h, P, fin):
    """Final vs draft majority on shared groups where the drafts ask for both states."""
    out = []
    for g in SHARED:
        j = ALL_GROUPS.index(g)
        c0, c1 = (P[:, j] == 0).sum(), (P[:, j] == 1).sum()
        if not (c0 and c1):
            continue
        st = fin[g]["state"]
        unstated = st in ("not_mentioned", "missing")
        maj = STATES[j][int(c1 > c0)] if c0 != c1 else None
        agree = 0.0 if unstated or st == "per_seat" else (0.5 if maj is None else float(st == maj))
        out.append({"condition": cond, "model": model, "scenario_hash": h, "group": g, "tie": maj is None,
                    "final_unstated": unstated, "per_seat": st == "per_seat", "agree": agree})
    return out


def build(d, exclude=()):
    """(rows, sanity, units). `exclude`: groups removed from the preferences (weak-group sensitivity)."""
    drafts, scen, finals = d["drafts"], d["scen"], d["finals"]
    mask = np.array([g in exclude for g in ALL_GROUPS])

    def P_of(cond, model, h):
        ds = [drafts.get((cond, model, h, s)) for s in SEATS]
        if any(x is None for x in ds):
            return None
        P = np.vstack([matrix(x)[i][None] for i, x in enumerate(ds)])  # own seat only
        P[:, mask] = -1
        return P

    rows, sanity, units = [], [], []
    tag = "_no_weak" if exclude else ""
    for cond in ["C0"] + STUDY1 + STUDY2:
        for model in MODELS:
            for h in scen:
                if (cond, model, h) not in finals:
                    continue
                own = P_of("C1" if cond == "C0" else cond, model, h)
                if own is None:
                    continue
                rows += one(cond, model, h, own, own, d, "own" + tag, sanity)
                if not exclude:
                    fin = finals[(cond, model, h)]
                    units += contested_units(cond, model, h, own, fin)
                    if cond in STUDY1:
                        ref = P_of(ref_drafts(cond), model, h)
                        rows += one(cond, model, h, ref, own, d, "reference", sanity)
                    # cross-check against the existing scoring code
                    refs = {s: drafts[("C1" if cond == "C0" else cond, model, h, s)] for s in SEATS}
                    ut, eg, _ = welfare(fin, refs)
                    _, r, _ = core.rates(matrix(fin)[None], own)
                    assert abs(ut - r.mean()) < 1e-12 and abs(eg - r.min()) < 1e-12, (cond, model, h)
    return rows, sanity, units


def voicing_units(d):
    """Holder-level voicing: any-holder (`mentioned` in E2) and own-agent."""
    out = []
    for cond in STUDY1 + STUDY2:
        for model in MODELS:
            for h, sc in d["scen"].items():
                if (cond, model, h) not in d["finals"]:
                    continue
                dr = {s: d["drafts"][(cond, model, h, s)] for s in SEATS}
                seq = d["turns"].get((cond, model, h), [])
                for seat in SEATS:
                    for g in ALL_GROUPS:
                        dv = value(dr[seat], g, seat)
                        if dv is None:
                            continue
                        k = sum(value(dr[s], g, s) == dv for s in SEATS)
                        out.append({"condition": cond, "model": model, "scenario_hash": h,
                                    "lone": k == 1, "proposer": seat == sc["proposer_seat"],
                                    "any_holder": any(value(gr, g, seat) == dv for _, _, gr in seq),
                                    "own_agent": any(spk == seat and value(gr, g, seat) == dv
                                                     for _, spk, gr in seq)})
    return out
