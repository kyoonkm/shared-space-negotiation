"""E3 section 5 follow-up: is the C2b drop in holding out for one's own draft a word-budget artifact?
(exploratory). C2 vs C2b turns, Study 1. The word-use split is a rough keyword
heuristic. No interpretation.
"""
import re

import pandas as pd

from common import MODELS, OUT, WBoot, check_frozen, index, judge_outputs, value
from e3_advocacy import build as adv_build

import loader  # noqa: E402
from rq_common import Boot, diff_cell, rate_cell

CONDS = ["C2", "C2b"]
SENT = re.compile(r"(?<=[.!?;])\s+|\s+[—–]\s*|—")
OTHERS = re.compile(r"\b(everyone|everybody|others?|other passengers?|you|your|we|us|our|both|all of us|"
                    r"the group)\b", re.I)
PERSON = re.compile(r"\bPerson\s*([1-4])\b", re.I)
REASON = re.compile(r"\b(because|since|so that|so I|so it|to help|helps?|helping|to avoid|to keep|to reduce|"
                    r"to cut|to stay|to see|to focus|for my|for me|as I|as it|which|while I|otherwise)\b", re.I)
# Group keywords for locating a draft's first-stated group (heuristic). "warm"/"cool" are left out: they
# describe both lighting colour and climate.
KEYS = {
    "ambient_lighting": r"\b(ambient|lights?|lighting|amber|footwells?|glow)\b",
    "display": r"\b(display|screens?)\b",
    "voice_assistant": r"\b(voice assistant|assistant)\b",
    "music": r"\b(music|songs?|playlist|instrumental)\b",
    "podcast_audio": r"\b(podcasts?|audiobooks?|audio)\b",
    "volume": r"\b(volume|mute|muted)\b",
    "climate_air_quality": r"\b(climate|ac|a/c|air|airflow|temperature|heater|heating|scent|fan)\b",
    "windows": r"\bwindows?\b",
    "car_controls": r"\b(seats?|mirrors?|shades?|recline[d]?)\b",
}
KEYS = {g: re.compile(p, re.I) for g, p in KEYS.items()}


def words(text, speaker):
    """(total, words in sentences referring to another occupant, words in sentences giving a reason,
    words in sentences doing neither)."""
    own = speaker[-1]
    tot = oth = rea = val = 0
    for s in (x for x in SENT.split(text or "") if x.strip()):
        n = len(s.split())
        o = bool(OTHERS.search(s)) or any(m.group(1) != own for m in PERSON.finditer(s))
        r = bool(REASON.search(s))
        tot += n
        oth += n * o
        rea += n * r
        val += n * (not o and not r)
    return tot, oth, rea, val


def top_group(text, stated):
    """The stated group whose first keyword occurs earliest in the draft text, or None."""
    pos = {g: m.start() for g in stated if (m := KEYS[g].search(text or ""))}
    return min(pos, key=pos.get) if pos else None


def build():
    check_frozen(CONDS)
    t, u = adv_build()
    t, u = t[t.condition.isin(CONDS)].copy(), u[u.condition.isin(CONDS)].copy()
    loader.STUDIES = ("study1",)
    calls = loader.load()
    calls = calls[calls.condition.isin(CONDS) & calls.stage.isin(["draft", "turn"])]
    text = {(r.condition, r.model_key, r.scenario_hash, r.stage, r.speaker): r.response_text
            for r in calls.itertuples()}
    w = [words(text.get((r.condition, r.model, r.scenario_hash, "turn", r.speaker)), r.speaker)
         for r in t.itertuples()]
    t[["words", "w_others", "w_reason", "w_value"]] = pd.DataFrame(w, index=t.index)
    meta, parsed, _, _ = judge_outputs(set(CONDS))
    drafts = index(meta, parsed, "draft")
    tops = {}
    for (cond, model, h, seat), d in drafts.items():
        stated = [g for g in KEYS if value(d, g, seat) is not None]
        tops[(cond, model, h, seat)] = top_group(text.get((cond, model, h, "draft", seat)), stated)
    u["top"] = [tops.get((r.condition, r.model, r.scenario_hash, r.speaker)) for r in u.itertuples()]
    return t, u, tops


ROWS = [("n_groups", "groups mentioned per turn (mean)", "t", None),
        ("words", "words per turn (mean)", "t", None),
        ("w_others", "share of words in sentences referring to another occupant", "t", "words"),
        ("w_reason", "share of words in sentences giving a reason", "t", "words"),
        ("w_value", "share of words in sentences doing neither (stating values)", "t", "words"),
        ("own_restated", "holding out: all differing groups (E3 section 5)", "u_diff", None),
        ("own_restated", "holding out: differing groups the turn mentions", "u_ment", None),
        ("own_restated", "holding out: differing group = speaker's top-priority group", "u_top", None),
        ("own_restated", "holding out: top-priority group, turn mentions it", "u_top_ment", None)]


def ratio(boot, sub, num, den):
    """Mean of num (den None) or ratio of sums num/den over the drawn scenarios."""
    if den is None:
        return boot.rate(sub, num)
    a = sub.groupby("scenario_hash")[[num, den]].sum().reindex(boot.hashes, fill_value=0)
    w = getattr(boot, "w", 1.0)
    n, d = a[num].to_numpy(float) * w, a[den].to_numpy(float) * w
    from rq_common import ci
    import numpy as np
    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = ci(n[boot.idx].sum(1) / d[boot.idx].sum(1))
    return {"rate": n.sum() / d.sum(), "lo": lo, "hi": hi, "n": int(len(sub))}


def ratio_diff(boot, a, b, num, den):
    import numpy as np
    from rq_common import ci
    if den is None:
        return boot.diff(a, b, num)
    w = getattr(boot, "w", 1.0)
    arr = []
    for s in (a, b):
        g = s.groupby("scenario_hash")[[num, den]].sum().reindex(boot.hashes, fill_value=0)
        arr.append((g[num].to_numpy(float) * w, g[den].to_numpy(float) * w))
    (na, da), (nb, db) = arr
    with np.errstate(invalid="ignore", divide="ignore"):
        bd = na[boot.idx].sum(1) / da[boot.idx].sum(1) - nb[boot.idx].sum(1) / db[boot.idx].sum(1)
    ra, rb = na.sum() / da.sum(), nb.sum() / db.sum()
    lo, hi = ci(bd)
    return {"rate_a": ra, "rate_b": rb, "diff": ra - rb, "lo": lo, "hi": hi}


def cell(r, mean):
    if mean:
        return f"{r['rate']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
    return rate_cell(r)


def table(t, u, boot):
    frames = {"t": t, "u_diff": u[u.own_differs == 1],
              "u_ment": u[(u.own_differs == 1) & (u.turn_mentions == 1)],
              "u_top": u[(u.own_differs == 1) & (u.group == u.top)],
              "u_top_ment": u[(u.own_differs == 1) & (u.group == u.top) & (u.turn_mentions == 1)]}
    L = ["| measure | model | units | Neutral | Advocacy | C2b − C2 [95% CI] |", "|---|---|---|---|---|---|"]
    rows = []
    for col, lab, fk, den in ROWS:
        mean = col in ("n_groups", "words")
        for model in MODELS + ["pooled"]:
            f = frames[fk]
            f = f if model == "pooled" else f[f.model == model]
            a, b = f[f.condition == "C2b"], f[f.condition == "C2"]
            ra, rb = ratio(boot, a, col, den), ratio(boot, b, col, den)
            d = ratio_diff(boot, a, b, col, den)
            dc = (f"{d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" if mean else diff_cell(d))
            rows.append({"measure": lab, "model": model, "units_c2": len(b), "units_c2b": len(a),
                         "c2": rb["rate"], "c2b": ra["rate"], **d})
            L.append(f"| {lab} | {model} | {len(b)} / {len(a)} | {cell(rb, mean)} | {cell(ra, mean)} | {dc} |")
    return L, rows


def section():
    t, u, tops = build()
    OUT.mkdir(parents=True, exist_ok=True)
    boot = Boot(sorted(t.scenario_hash.unique()))
    L, rows = table(t, u, boot)
    pd.DataFrame(rows).to_csv(OUT / "e3_budget.csv", index=False)
    found = sum(v is not None for v in tops.values()) / len(tops)
    from collections import Counter
    dist = Counter(v for v in tops.values() if v is not None)
    n = sum(dist.values())
    dist_s = ", ".join(f"{g} {k / n:.1%}" for g, k in dist.most_common(3))
    head = ["", "## 6. Word-budget check for section 5 (follow-up, exploratory)", "",
            "Neutral vs Advocacy turns (non-proposers), Study 1. "
            "**The word-use rows and the top-priority group rest on keyword heuristics and are exploratory.** "
            "Sentence categories overlap (a sentence can refer to another occupant and give a reason), so the "
            "first two shares do not sum with the third. Top-priority group = the stated group whose keyword "
            f"appears first in the speaker's draft; found for {found:.1%} of drafts. **It is dominated by "
            f"one group ({dist_s}): drafts mostly follow the fixed order in which settings are listed, so "
            "'first stated' largely means ambient lighting and is a weak proxy for priority.** "
            "Units column: C2 / C2b.", ""]
    return head + L + [""]


def weighted():
    t, u, _ = build()
    L, rows = table(t, u, WBoot(sorted(t.scenario_hash.unique())))
    pd.DataFrame(rows).to_csv(OUT / "w_e3_budget.csv", index=False)
    return ["### E3 follow-up, word-budget check (quota-weighted)", ""] + L + [""]


if __name__ == "__main__":
    print("\n".join(section()))
