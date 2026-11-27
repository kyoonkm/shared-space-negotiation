"""Qualitative listing for E3 section 5: C2b turns where, on at least one group, the speaker's
own draft value differs from the current proposal and the turn does not restate it. 10 turns, spread over the
three models, fixed seed. Scenarios containing any sealed hand-coding turn are excluded entirely, so no
judge state derived from a sealed turn (including the current proposal it may have set) is shown
(sealed turns). Prints raw text; no interpretation.
"""
import random

from common import ALL_GROUPS, MODELS, OUT, check_frozen, index, judge_outputs, scenarios, value

import loader  # noqa: E402
from rq_common import NOT_STATED

COND, N, SEED = "C2b", 10, 20261030


def main():
    check_frozen([COND])
    meta, parsed, sealed, _ = judge_outputs({COND})
    sealed_scen = {(meta[c]["model"], meta[c]["scenario_hash"]) for c in sealed}
    scen = scenarios("common_300.jsonl")
    drafts = index(meta, parsed, "draft")
    turns = {(m["model"], m["scenario_hash"], m["speaker"]): parsed[c]
             for c, m in meta.items() if m["condition"] == COND and m["text_type"] == "turn" and c in parsed}
    cases = {m: [] for m in MODELS}
    for model in MODELS:
        for h, sc in scen.items():
            if (model, h) in sealed_scen:
                continue
            seed = drafts.get((COND, model, h, sc["proposer_seat"]))
            if seed is None:
                continue
            current = {g: (seed[g]["state"] if seed[g]["state"] not in NOT_STATED else None, sc["proposer_seat"],
                           "seed draft") for g in ALL_GROUPS}
            for speaker in [s for s in sc["seat_order"] if s != sc["proposer_seat"]]:
                out, own = turns.get((model, h, speaker)), drafts.get((COND, model, h, speaker))
                if out is None or own is None:
                    continue
                gr = out["groups"]
                hits = []
                for g in ALL_GROUPS:
                    ov, (cur, src, kind) = value(own, g, speaker), current[g]
                    if ov is not None and cur is not None and ov != cur and value(gr, g, speaker) != ov:
                        hits.append((g, ov, cur, f"{kind} of {src}", gr[g]["state"]))
                if hits:
                    cases[model].append((h, speaker, hits))
                for g in ALL_GROUPS:
                    t = gr[g]["state"]
                    if current[g][0] is not None and t not in NOT_STATED:
                        current[g] = (t, speaker, "turn")
    rng = random.Random(SEED)
    per = {m: N // 3 + (1 if i < N % 3 else 0) for i, m in enumerate(MODELS)}
    picked = [(m, c) for m in MODELS for c in rng.sample(cases[m], per[m])]

    loader.STUDIES = ("study1",)
    calls = loader.load()
    calls = calls[(calls.condition == COND) & calls.stage.isin(["draft", "turn"])]
    text = {(r.model_key, r.scenario_hash, r.stage, r.speaker): r.response_text for r in calls.itertuples()}

    L = [f"# E3 section 5 cases: {COND} turns that do not restate a differing own-draft value", "",
         f"Eligible turns (sealed-turn scenarios excluded): " +
         ", ".join(f"{m} {len(cases[m])}" for m in MODELS) + f". Sampled {N}, seed {SEED}. "
         "`current proposal` = RQ1 current proposal for that group before the turn; "
         "`turn states` = the judge's state for the group in this turn. No interpretation.", ""]
    for i, (model, (h, speaker, hits)) in enumerate(picked, 1):
        sc = scen[h]
        L += [f"## {i}. {model} · scenario `{h}` · speaker {speaker} ({sc['seats'][speaker]['phrase']}) · "
              f"proposer {sc['proposer_seat']}", "",
              "| group | own draft | current proposal | set by | turn states |", "|---|---|---|---|---|"]
        L += [f"| {g} | {ov} | {cur} | {src} | {ts} |" for g, ov, cur, src, ts in hits]
        L += ["", f"**{speaker}'s draft:**", "", "> " + (text.get((model, h, "draft", speaker)) or "(missing)")
              .replace("\n", "\n> "), "", f"**{speaker}'s turn:**", "",
              "> " + (text.get((model, h, "turn", speaker)) or "(missing)").replace("\n", "\n> "), ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e3_advocacy_sample.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
