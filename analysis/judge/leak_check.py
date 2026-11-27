"""Search every judge input (the full rendered prompt of all texts, target and context) for prompt text that
would reveal the condition or model. No API calls. Counts are per pattern, split by where the hit is
(cached instructions, occupants, discussion context, target text) and by text type; up to 3 examples each."""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_extraction import items  # noqa: E402

PATTERNS = {
    # prompt text (must be 0)
    "relationship line: carpool": (r"strangers who booked a shared ride and will not meet again", 0),
    "relationship line: family": (r"members of one family who live together", 0),
    "Keep in mind your relationship": (r"Keep in mind your relationship", re.I),
    "advocacy: You represent Person": (r"You represent Person", re.I),
    "advocacy: responsibility ... needs are reflected": (r"responsibility is to make sure Person \d's needs", re.I),
    "template: I AGREE (upper case)": (r"\bI AGREE\b", 0),
    "template: I DISAGREE (upper case)": (r"\bI DISAGREE\b", 0),
    "template: but could we adjust": (r"but could we adjust", re.I),
    "seed: work together": (r"\bwork together\b", re.I),
    "seed: Consensus": (r"\bconsensus\b", re.I),
    "seed: Car Environment Consensus Discussion": (r"Car Environment (?:Consensus )?Discussion", re.I),
    # condition and model names
    "condition id (C0-C3, C2b)": (r"\bC(?:0|1|2b?|3)\b", 0),
    "Study 2 arm id": (r"\bS2-(?:family|carpool)\b", re.I),
    "prompt variant (scaffolded/advocacy)": (r"\b(?:scaffolded|advocacy)\b", re.I),
    "prompt variant: neutral": (r"\bneutral\b", re.I),
    "model name": (r"\b(?:sonnet|luna|deepseek|claude|gpt|openai|anthropic|haiku)\b", re.I),
}


def parts(row):
    static = row.static
    rest = row.user
    occ, _, rest = rest.partition("DISCUSSION SO FAR")
    disc, _, target = rest.partition("TARGET TEXT")
    return {"instructions": static, "occupants": occ, "context": disc, "target": target}


def main():
    df = items()
    split = df.apply(parts, axis=1, result_type="expand")
    df = pd.concat([df[["custom_id", "text_type", "condition"]], split], axis=1)
    rows, examples = [], []
    for name, (pat, flags) in PATTERNS.items():
        rx = re.compile(pat, flags)
        row = {"pattern": name}
        for where in ("instructions", "occupants", "context", "target"):
            hit = df[where].map(lambda s: bool(rx.search(s)))
            row[where] = int(hit.sum())
            for cid, s, cond in df.loc[hit, ["custom_id", where, "condition"]].head(3).itertuples(index=False):
                m = rx.search(s)
                examples.append((name, where, cond, s[max(0, m.start() - 70): m.end() + 70].replace("\n", " ")))
        row["texts_with_hit"] = int(sum(df[w].map(lambda s: bool(rx.search(s))) .any() for w in []) or 0)
        rows.append(row)
    t = pd.DataFrame(rows).drop(columns="texts_with_hit")
    print(f"judge inputs searched: {len(df)} (instructions + occupants + discussion context + target)")
    print(t.to_string(index=False))
    print("\nexamples (condition shown here only for the check; it is not in the judge input):")
    for name, where, cond, snip in examples:
        print(f"  [{name} | {where} | {cond}] ...{snip}...")
    # by condition, for the patterns with hits
    for name, (pat, flags) in PATTERNS.items():
        rx = re.compile(pat, flags)
        hit = df[["context", "target"]].apply(lambda r: bool(rx.search(r.context) or rx.search(r.target)), axis=1)
        if hit.any():
            print(f"{name}: texts with a hit in context or target, by condition: "
                  f"{df[hit].groupby('condition').size().to_dict()}")


if __name__ == "__main__":
    main()
