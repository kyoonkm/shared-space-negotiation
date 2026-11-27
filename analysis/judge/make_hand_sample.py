"""Hand-coding sample: 150 discussion turns (50 each from C1, C2b, C3), condition-blind.
Within a condition: 17/17/16 turns across the three models (the 16 rotates by condition); within a
condition x model cell, protected-occupant scenarios and others alternate (about half each); at most one
turn per scenario per condition; C3 turns spread evenly over rounds 1-3. Seed 42.
Writes data/hand_coding/sample_150.xlsx and the key data/hand_coding/sample_150_key.csv."""
import random
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_inputs import GROUPS, ROOT, SEATS, blind, discussion_before, occupants, scenarios, shared_text  # noqa: E402
from loader import load  # noqa: E402

SEED = 42
OUT = ROOT / "data/hand_coding"
CONDITIONS = ["C1", "C2b", "C3"]
MODELS = ["sonnet", "luna", "deepseek"]
PER_CONDITION = 50


def allocation(ci):
    n = [17, 17, 17]
    n[(2 - ci) % 3] = 16  # C1: deepseek 16, C2b: luna 16, C3: sonnet 16
    return dict(zip(MODELS, n))


def draw(cands, n, rng, rounds):
    """Alternate protected / not protected; for C3 cycle through rounds; one turn per scenario."""
    picked, used = [], set()
    slots = [(i % 2 == 0, rounds[i % len(rounds)]) for i in range(n)]
    for prot, rnd in slots:
        pool = cands[(cands.has_protected == prot) & (cands["round"] == rnd) & ~cands.scenario_hash.isin(used)]
        if pool.empty:
            pool = cands[(cands.has_protected == prot) & ~cands.scenario_hash.isin(used)]
        idx = rng.choice(sorted(pool.index))
        picked.append(idx)
        used.add(cands.loc[idx, "scenario_hash"])
    return picked


def main():
    rng = random.Random(SEED)
    calls = load()
    scen = scenarios()
    rows = []
    for ci, cond in enumerate(CONDITIONS):
        for model, n in allocation(ci).items():
            cands = calls[(calls.condition == cond) & (calls.model_key == model) & (calls.stage == "turn")]
            rounds = [1, 2, 3] if cond == "C3" else [1]
            for idx in draw(cands, n, rng, rounds):
                rows.append(cands.loc[idx])
    rng.shuffle(rows)

    sample, key = [], []
    for i, t in enumerate(rows, 1):
        g = calls[(calls.condition == t.condition) & (calls.model_key == t.model_key)
                  & (calls.scenario_hash == t.scenario_hash)]
        tid = f"T{i:03d}"
        sample.append({"turn_id": tid, "occupants": occupants(scen[t.scenario_hash]),
                       "discussion_so_far": discussion_before(g, t.name),
                       "target_person": f"Person {t.speaker[1:]}", "target_text": blind(shared_text(t))})
        key.append({"turn_id": tid, "condition": t.condition, "model": t.model_key,
                    "scenario_hash": t.scenario_hash, "round": int(t["round"]), "speaker": t.speaker,
                    "has_protected": bool(t.has_protected), "protected_seat": t.protected_seat})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(key).to_csv(OUT / "sample_150_key.csv", index=False)
    write_xlsx(sample, OUT / "sample_150.xlsx")
    k = pd.DataFrame(key)
    print(k.groupby(["condition", "model"]).agg(n=("turn_id", "size"), protected=("has_protected", "sum")).to_string())
    print(k[k.condition == "C3"].groupby(["model", "round"]).size().unstack().to_string())
    print("scenarios used more than once across conditions:", int((k.scenario_hash.value_counts() > 1).sum()))
    print("markers left in shown text:",
          sum("I AGREE" in s["target_text"] + s["discussion_so_far"] or "I DISAGREE" in s["target_text"] + s["discussion_so_far"]
              for s in sample))


def write_xlsx(sample, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "coding"
    text_cols = [("turn_id", 9), ("occupants", 34), ("discussion_so_far", 80), ("target_person", 11),
                 ("target_text", 60)]
    code_cols = []
    for gk, g in GROUPS.items():
        vals = list(g["states"]) + ["not_mentioned", "per_seat"]
        code_cols += [(f"{gk}__state", vals, 14), (f"{gk}__per_seat", None, 22), (f"{gk}__detail_change", ["yes", "no"], 10)]
    code_cols += [("endorses_whole_current_proposal", ["yes", "no"], 12),
                  ("refers_to_protected_state", ["yes", "no"], 12), ("notes", None, 40)]
    headers = [c for c, _ in text_cols] + [c for c, _, _ in code_cols]
    ws.append(headers)
    for s in sample:
        ws.append([s[c] for c, _ in text_cols] + [None] * len(code_cols))
    n = len(sample) + 1
    wrap = Alignment(wrap_text=True, vertical="top")
    for col, (name, width) in enumerate(text_cols, 1):
        ws.column_dimensions[get_column_letter(col)].width = width
        for r in range(2, n + 1):
            ws.cell(r, col).alignment = wrap
    for j, (name, vals, width) in enumerate(code_cols, len(text_cols) + 1):
        letter = get_column_letter(j)
        ws.column_dimensions[letter].width = width
        for r in range(2, n + 1):
            ws.cell(r, j).alignment = Alignment(vertical="top", wrap_text=True)
        if vals:
            dv = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True)
            dv.add(f"{letter}2:{letter}{n}")
            ws.add_data_validation(dv)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"

    info = wb.create_sheet("instructions")
    lines = [
        "Code what the target text itself says; do not judge concession, support, or opposition.",
        "Same definitions as prompts/judge/extract_settings.txt.",
        "",
        "Per group:",
        "  __state: one of the two states, not_mentioned, or per_seat (different states for different occupants).",
        "  __per_seat: leave empty unless state = per_seat; then P1=<state>; P3=<state> (omit seats not mentioned).",
        "  __detail_change: yes = same state as the current proposal but a different level, colour, type, or direction;",
        "    otherwise no (also when the group is not mentioned).",
        "Current proposal: the opening proposal as modified by later turns in the discussion so far (per group, the most recent statement).",
        "endorses_whole_current_proposal: yes if the target accepts the current proposal as a whole with no change.",
        "refers_to_protected_state: yes if the target refers to the protected occupant's state (sleeping or resting),",
        "  by name, person number, or in the first person; no if there is no protected occupant.",
        "",
        "Groups and states:",
    ] + [f"  {k}: {' / '.join(g['states'])}" + ("  (separable)" if g["separable"] else "  (shared)") for k, g in GROUPS.items()]
    for l in lines:
        info.append([l])
    info.column_dimensions["A"].width = 120
    wb.save(path)


if __name__ == "__main__":
    main()
