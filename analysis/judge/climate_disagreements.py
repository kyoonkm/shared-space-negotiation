"""List the climate_air_quality disagreements between the hand coding and the judge on the development
turns, with the target text, both labels, and the coder's notes. Description only. No API calls."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/outputs/judge/climate_disagreements.md"
GROUP = "climate_air_quality"


def main(run="extract_settings_v5", coding="sample_150_coding_2026-10-29-09-08.csv"):
    units = pd.read_csv(ROOT / "analysis/outputs/judge/kappa_units.csv")
    bad = units[(units.group == GROUP) & (~units.agree)]
    hand = pd.read_csv(ROOT / "data/hand_coding" / coding).set_index("turn_id")
    key = pd.read_csv(ROOT / "data/hand_coding/sample_150_key.csv").set_index("turn_id")
    req = {}
    for line in open(ROOT / "runs/judge" / run / "requests.jsonl", encoding="utf-8"):
        r = json.loads(line)
        req[r["custom_id"]] = r["messages"][0]["content"]

    rows = []
    for t in sorted(bad.turn_id.unique()):
        k = key.loc[t]
        u = req[f"{k.condition}_{k.model}_{k.scenario_hash}_turn_{k.speaker}_{int(k['round'])}"]
        target = u.split("TARGET TEXT ")[1].split("\n\nAnswer only")[0].strip()
        disc = u.split('"(none)" if there are none):\n')[1].split("\n\nTARGET TEXT")[0]
        sub = bad[bad.turn_id == t]
        fields = "; ".join(f"**{r.field}** human `{r.human}` / judge `{r.judge}`" for r in sub.itertuples())
        note = hand.loc[t, "notes"]
        rows.append({"turn": t, "condition": k.condition, "model": k.model, "fields": fields,
                     "prev": disc.split("\n\n")[-1].strip(), "target": target,
                     "notes": "" if pd.isna(note) else str(note)})

    n_state = int((bad.field == "state").sum())
    n_dc = int((bad.field == "detail_change").sum())
    over = int(((bad.field == "detail_change") & (bad.human == "no") & (bad.judge == "yes")).sum())
    lines = [f"# {GROUP}: human-judge disagreements on the development turns", "",
             f"Run `{run}`, {len(bad.turn_id.unique())} of 31 hand-coded turns. "
             f"{n_state} state disagreements, {n_dc} detail_change disagreements "
             f"({over} of them human `no` / judge `yes`). Description only; no rule was changed in response.", ""]
    for r in rows:
        lines += [f"## {r['turn']} ({r['condition']}, {r['model']})", "", r["fields"], "",
                  f"- Previous turn: {r['prev']}", f"- **Target:** {r['target']}"]
        if r["notes"]:
            lines.append(f"- Coder's note: {r['notes']}")
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT), f"({len(rows)} turns)")


if __name__ == "__main__":
    main(*sys.argv[1:])
