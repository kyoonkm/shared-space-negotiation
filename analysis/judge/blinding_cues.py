"""Known limits on blinding: style cues left in discussion turns after the template wording is removed,
counted per condition. Writes analysis/outputs/descriptive/blinding_cues.md. No API calls."""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_inputs import TEMPLATE, blind, shared_text  # noqa: E402
from loader import OUT, load  # noqa: E402

CUES = {
    "template wording left (I AGREE / I DISAGREE / but could we adjust)": r"\bI (?:DIS)?AGREE\b|but could we adjust\b",
    "empty after removal (turn was only template wording)": None,
    "starts with 'With ' (remnant of 'I AGREE with ...')": r"^With\b",
    "'parts of this/it' (remnant of 'I DISAGREE with parts of ...')": r"\bparts of (?:this|it)\b",
    "'could we' (request phrasing modelled on the template)": r"\bcould we\b",
    "lowercase 'I agree' / 'I disagree'": r"\bI (?:dis)?agree\b",
    "'represent' / 'on behalf of' (advocacy wording)": r"\brepresent\w*\b|\bon behalf of\b",
    "'consensus'": r"\bconsensus\b",
    "'round' / 'again' / 'as discussed' (multi-round references)": r"\bround\b|\bagain\b|\bas (?:we )?discussed\b",
}


def main():
    calls = load()
    t = calls[calls.stage == "turn"].copy()
    t["shown"] = [blind(shared_text(r)) for _, r in t.iterrows()]
    t["had_template"] = [bool(TEMPLATE.search(shared_text(r))) for _, r in t.iterrows()]
    conds = ["C1", "C2", "C2b", "C3", "S2-family", "S2-carpool"]
    rows = []
    for name, pat in CUES.items():
        row = {"cue": name}
        for c in conds:
            s = t[t.condition == c].shown
            hit = (s == "") if pat is None else s.str.contains(pat, regex=True, flags=re.IGNORECASE if "lowercase" not in name and "template" not in name else 0)
            row[c] = f"{hit.mean():.3f}"
        rows.append(row)
    tab = pd.DataFrame(rows)
    n = t.groupby("condition").size().reindex(conds)
    had = t.groupby("condition").had_template.mean().reindex(conds)
    lines = ["# Known limits on blinding (discussion turns)", "",
             "Removed: the fixed Appendix A wording (`I AGREE`, `I AGREE, but could we adjust...`, `I DISAGREE`, "
             "with brackets, the template's `but` / `could we`, and `because` after `I DISAGREE`); the content is kept. "
             "Cells: share of turns in the condition whose shown text contains the cue (all models).", "",
             "Turns per condition: " + ", ".join(f"{c} {int(n[c])}" for c in conds) + ".",
             "Share of turns that contained template wording before removal: "
             + ", ".join(f"{c} {had[c]:.3f}" for c in conds) + ".", "",
             tab.to_markdown(index=False), ""]
    (OUT / "blinding_cues.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
