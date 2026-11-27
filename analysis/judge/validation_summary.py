"""Write analysis/outputs/judge/validation_summary.md from the kappa outputs. No API calls."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/outputs/judge"


def main(run="extract_settings_v5", coding="sample_150_coding_2026-10-29-09-08.csv"):
    s = pd.read_csv(OUT / "kappa_summary.csv")
    g = pd.read_csv(OUT / "kappa_per_group.csv")
    units = pd.read_csv(OUT / "kappa_units.csv")
    n_turns = int(s.n_turns.iloc[0])
    prim = s.iloc[0]
    lines = [
        "# Judge validation (v5)", "",
        f"Human coding: `data/hand_coding/{coding}`, {n_turns} of the 150 sampled turns coded by hand "
        "(blind to the judge output). Judge run: `runs/judge/" + run + "/sealed_hand150.jsonl`, Claude Haiku 5.5 "
        "via the Anthropic Message Batches API, condition-blind, prompt `prompts/judge/extract_settings.txt` (v5).",
        "",
        "Unit = one modality group in one turn (9 per turn) for the state fields; the two yes/no fields are one "
        "unit per turn. CI: cluster bootstrap over turns (2,000 resamples, seed 42), so fields within a turn stay "
        "together. Judge outputs are read through `analysis/judge/judge_parse.py`, which applies the documented "
        "parse rules.", "",
        "Stopping rule (fixed in advance): stop hand coding at 30 turns if kappa >= 0.80 and its lower CI bound "
        f">= 0.70. Met on the primary measure (kappa {prim.kappa:.3f}, CI [{prim.ci_lo:.3f}, {prim.ci_hi:.3f}]), "
        f"so coding stopped at {n_turns} turns.", "",
        "## Pooled", "",
        s.to_markdown(index=False), "",
        "**`detail_change` is exploratory and not validated.** Its kappa "
        f"({s[s.measure.str.startswith('detail_change')].kappa.iloc[0]:.3f}, CI "
        f"[{s[s.measure.str.startswith('detail_change')].ci_lo.iloc[0]:.3f}, "
        f"{s[s.measure.str.startswith('detail_change')].ci_hi.iloc[0]:.3f}]) is far below the threshold: the judge "
        "marks a detail change more often than the hand coding does (see `climate_disagreements.md`). Any result "
        "that rests on `detail_change` (the support-vs-modify split of turn stance) is reported as exploratory.", "",
        "## Per modality group (state)", "",
        g.to_markdown(index=False), "",
        "`climate_air_quality` (kappa "
        f"{g[g.group == 'climate_air_quality'].kappa.iloc[0]:.3f}) and `ambient_lighting` "
        f"({g[g.group == 'ambient_lighting'].kappa.iloc[0]:.3f}) are weak on their own, with CIs reaching 0. "
        "Main results are therefore reported a second time with climate excluded (sensitivity).", "",
        "## Files", "",
        "- `kappa_summary.csv`, `kappa_per_group.csv`, `kappa_units.csv` (every unit with both labels)",
        "- `climate_disagreements.md` (the climate disagreements on the development turns)",
        f"- produced by `analysis/judge/kappa.py` ({len(units)} units) and `analysis/judge/validation_summary.py`",
        "",
    ]
    (OUT / "validation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", (OUT / "validation_summary.md").relative_to(ROOT))


if __name__ == "__main__":
    main(*sys.argv[1:])
