"""Size of the full judge extraction: number of texts (drafts, turns, aggregator outputs, C0 outputs) per
condition x model, and estimated input/output tokens. No API calls.

Input tokens: every prompt is rendered exactly as the judge would receive it; characters are converted
to tokens with the chars-per-token ratio measured on the Sonnet 5.5 calls in the logs (logged
input_tokens vs request characters). The judge's own tokenizer may differ. Output tokens: two compact
filled answers bracket the range (every group not_mentioned with per_seat ""; every group per_seat with
all four seats listed), serialized and converted the same way. Cost: Haiku 5.5 Batch prices below,
without and with cache reads for the static prefix (cache writes not priced). The static prompt prefix (everything before OCCUPANTS) is
reported separately because it can be cached."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_inputs import GROUPS, SEATS, discussion_before, render_prompt, scenarios, shared_text  # noqa: E402
from loader import OUT, load  # noqa: E402


def chars_per_token(calls):
    s = calls[(calls.model_key == "sonnet") & (calls.execution == "regular") & calls.input_tokens.notna()]
    chars = s.request_messages.map(lambda ms: sum(len(m["content"]) if isinstance(m["content"], str)
                                                  else sum(len(p.get("text", "")) for p in m["content"]) for m in ms))
    return float(chars.sum() / pd.to_numeric(s.input_tokens).sum())


# Haiku 5.5 Batch prices, USD per million tokens (to be confirmed in the Console)
PRICE_IN, PRICE_OUT, PRICE_CACHE_READ = 0.05, 0.25, 0.01


def answer(state, per_seat):
    return json.dumps({"groups": {k: {"state": state(g), "per_seat": per_seat(g), "detail_change": "no"}
                                  for k, g in GROUPS.items()},
                       "endorses_whole_current_proposal": "no", "refers_to_protected_state": "no"},
                      separators=(",", ":"))


def main():
    calls = load()
    scen = scenarios()
    cpt = chars_per_token(calls)
    rows = []
    for (cond, model, h), g in calls.groupby(["condition", "model_key", "scenario_hash"]):
        sc = scen[h]
        if cond == "C0":
            c = g.iloc[0]
            rows.append((cond, model, "c0_output", len(render_prompt(sc, None, "Final setting", c.response_text))))
            continue
        for _, c in g[g.stage == "draft"].iterrows():
            rows.append((cond, model, "draft", len(render_prompt(sc, None, f"Person {c.speaker[1:]}", shared_text(c)))))
        for idx, c in g[g.stage == "turn"].iterrows():
            rows.append((cond, model, "turn", len(render_prompt(sc, discussion_before(g, idx),
                                                                f"Person {c.speaker[1:]}", shared_text(c)))))
        a = g[g.stage == "aggregate"].iloc[0]
        rows.append((cond, model, "aggregator_output", len(render_prompt(sc, None, "Final setting", a.response_text))))
    df = pd.DataFrame(rows, columns=["condition", "model", "text_type", "prompt_chars"])
    df["input_tokens_est"] = df.prompt_chars / cpt
    a1 = len(answer(lambda g: "not_mentioned", lambda g: "")) / cpt
    a2 = len(answer(lambda g: "per_seat", lambda g: "; ".join(f"{s}={g['states'][i % 2]}"
                                                             for i, s in enumerate(SEATS)))) / cpt
    out_min, out_max = min(a1, a2), max(a1, a2)
    template = (Path(__file__).resolve().parents[2] / "prompts/judge/extract_settings.txt").read_text()
    from judge_inputs import render_decision_space
    prefix = template.split("OCCUPANTS:")[0].format(decision_space=render_decision_space())
    prefix_tokens = len(prefix) / cpt
    t = (df.groupby(["condition", "model", "text_type"])
           .agg(n_texts=("prompt_chars", "size"), input_tokens_est=("input_tokens_est", "sum"))
           .reset_index())
    t["output_tokens_min"] = t.n_texts * out_min
    t["output_tokens_max"] = t.n_texts * out_max
    t = t.round(0)
    t.to_csv(OUT / "judge_extraction_size.csv", index=False)
    wide = t.pivot_table(index=["condition", "model"], columns="text_type", values="n_texts", fill_value=0).astype(int)
    print(f"chars per token (Sonnet logs): {cpt:.3f}; output per text: {out_min:.0f}-{out_max:.0f} tokens; "
          f"static prefix: {prefix_tokens:.0f} tokens per text, {prefix_tokens * len(df):,.0f} in total")
    print(wide.to_string())
    tot = t.groupby("text_type")[["n_texts", "input_tokens_est", "output_tokens_min", "output_tokens_max"]].sum()
    tot.loc["total"] = tot.sum()
    print(tot.astype(int).to_string())
    n, tin = int(tot.loc["total", "n_texts"]), tot.loc["total", "input_tokens_est"]
    pre = prefix_tokens * n
    for label, out in [("min", tot.loc["total", "output_tokens_min"]), ("max", tot.loc["total", "output_tokens_max"])]:
        no_cache = tin / 1e6 * PRICE_IN + out / 1e6 * PRICE_OUT
        cached = (tin - pre) / 1e6 * PRICE_IN + pre / 1e6 * PRICE_CACHE_READ + out / 1e6 * PRICE_OUT
        print(f"cost ({label} output): no cache ${no_cache:,.2f}; prefix cache-read on every text ${cached:,.2f}")


if __name__ == "__main__":
    main()
