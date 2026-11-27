"""C. Study 2 text measures (RQ3): relationship mention rate in drafts and, separately, in discussion
turns. Study 2 arms (family, carpool) and, for reference, C2 restricted to the same 150 scenarios.
Case-insensitive whole-word match on the raw response text; curly apostrophes are normalized first."""
import json
import re

import pandas as pd

from loader import OUT, ROOT, load

KEYWORDS = ["family", "families", "relative", "parent", "mother", "father", "sister", "brother",
            "sibling", "child", "kids", "stranger", "strangers", "shared ride", "carpool", "rideshare",
            "fellow passenger", "we'll see each other", "never meet"]
PATTERN = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in KEYWORDS) + r")\b", re.IGNORECASE)
ARMS = {"S2-family": "family", "S2-carpool": "carpool", "C2": "C2 (same 150, reference)"}


def normalize(text):
    return (text or "").replace("’", "'").replace("‘", "'")


def hits(text):
    return [m.group(0).lower() for m in PATTERN.finditer(normalize(text))]


def main():
    s2 = {json.loads(l)["scenario_hash"] for l in open(ROOT / "scenarios/study2_150.jsonl") if l.strip()}
    calls = load()
    d = calls[calls.condition.isin(ARMS) & calls.stage.isin(["draft", "turn"]) & calls.scenario_hash.isin(s2)].copy()
    d["hits"] = d.response_text.map(hits)
    d["mention"] = d.hits.map(bool)
    d["arm"] = d.condition.map(ARMS)
    rate = (d.groupby(["arm", "model_key", "stage"])
             .agg(n_texts=("mention", "size"), n_with_mention=("mention", "sum"),
                  n_scenarios=("scenario_hash", "nunique"))
             .reset_index())
    rate["mention_rate"] = (rate.n_with_mention / rate.n_texts).round(4)
    rate.to_csv(OUT / "C_relationship_mention_rate.csv", index=False)
    kw = d.explode("hits").dropna(subset=["hits"])
    per_kw = kw.groupby(["arm", "model_key", "stage", "hits"]).size().rename("n_matches").reset_index()
    per_kw.rename(columns={"hits": "keyword"}).to_csv(OUT / "C_relationship_keyword_counts.csv", index=False)
    # "relative" also matches "relative to"; reported separately, list unchanged
    rel_to = d.response_text.map(lambda t: len(re.findall(r"\brelative\s+to\b", normalize(t), re.IGNORECASE)))
    d["relative_to"] = rel_to
    rt = d.groupby(["arm", "model_key", "stage"]).relative_to.sum().rename("n_relative_to").reset_index()
    rt.to_csv(OUT / "C_relative_to_counts.csv", index=False)
    print(rate.to_string(index=False))
    print(per_kw.to_string(index=False))
    print("'relative to' total:", int(rt.n_relative_to.sum()))


if __name__ == "__main__":
    main()
