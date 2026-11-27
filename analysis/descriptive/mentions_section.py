"""Study 2 relationship-mention rate, rendered next to the RQ3 contrast.
Source: analysis/descriptive/relationship_mentions.py (keyword match on raw response text).
"""
import pandas as pd

from rq_common import MODELS, OUT, clabel


def section():
    """Relationship-mention rate next to the primary contrast (analysis/descriptive/relationship_mentions.py)."""
    f = OUT / "descriptive/C_relationship_mention_rate.csv"
    if not f.exists():
        return ["", "## 5. Relationship-mention rate", "",
                "Not available: run `analysis/descriptive/relationship_mentions.py` first.", ""]
    t = pd.read_csv(f)
    t = t[t.arm.isin(["family", "carpool"])].copy()
    t["model_key"] = pd.Categorical(t.model_key, MODELS, ordered=True)
    L = ["", "## 5. Relationship-mention rate (context for section 2)", "",
         "Share of texts containing a relationship keyword, from "
         "`analysis/descriptive/relationship_mentions.py` (keyword match on the raw response text, not a "
         "judge field). The relationship is stated, never requested, so this is uptake, not compliance; it "
         "is reported, not a gate.", "",
         "| model | arm | drafts with a mention | turns with a mention |", "|---|---|---|---|"]
    for m in MODELS:
        for arm in ("family", "carpool"):
            r = {row.stage: row for _, row in t[(t.model_key == m) & (t.arm == arm)].iterrows()}
            def c(stage):
                x = r.get(stage)
                return "–" if x is None else f"{x.n_with_mention}/{x.n_texts} ({x.mention_rate:.1%})"
            L.append(f"| {m} | {clabel(arm)} | {c('draft')} | {c('turn')} |")
    L += ["", "Neutral on the same 150 scenarios is 0/600 drafts and 0/450 turns for all three models "
          "(no relationship line in that prompt). One `carpool` DeepSeek turn match is the phrase "
          "\"relative to\" and is counted separately in `C_relative_to_counts.csv`.", ""]
    return L

