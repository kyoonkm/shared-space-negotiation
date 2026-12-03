"""Decision step (paper, Appendix C.4): code the rerun final settings with the same judge as the original runs.

Same prompt rendering, model (HAIKU_MODEL_ID), parameters, and Message Batches path as analysis/judge/run_extraction.py;
only the texts differ. Logs go to runs/judge/extract_settings_decision_step/, append-only.

    python analysis/decision_step/judge_finals.py                 count texts and estimate cost (no API calls)
    python analysis/decision_step/judge_finals.py --submit --yes  submit the batches (costs money)
    python analysis/decision_step/judge_finals.py --collect       download finished results
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/judge"))
from judge_inputs import render_prompt, scenarios  # noqa: E402
from run_extraction import CHARS_PER_TOKEN, PRICE_IN, PRICE_OUT, SPLIT, api_schema, collect, env, submit  # noqa: E402

RUNS = ROOT / "runs/decision_step"
OUT = ROOT / "runs/judge/extract_settings_decision_step"


def items():
    scen = scenarios()
    rows = []
    for path in sorted(RUNS.glob("*/*/calls.jsonl")):
        last = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                last[c["scenario_hash"]] = c  # a retried scenario: the last record stands
        for c in last.values():
            if c.get("finish_reason") == "error":
                continue  # provider error mid-stream, not yet retried
            text = "\n".join(l for l in c["response_text"].splitlines()
                             if not l.strip().upper().startswith("SHARES:")).strip()  # shares arm
            prompt = render_prompt(scen[c["scenario_hash"]], None, "Final setting", text)
            static, rest = prompt.split(SPLIT, 1)
            cid = f"{c['condition']}_{c['model_key']}_{c['scenario_hash']}_aggregate_aggregator_x"
            rows.append({"custom_id": cid, "text_type": "aggregator_output", "study": c["study"],
                         "condition": c["condition"], "model": c["model_key"], "scenario_hash": c["scenario_hash"],
                         "stage": "aggregate", "speaker": "aggregator", "round": None,
                         "source_run_id": c["source_run_id"], "static": static, "user": SPLIT + rest})
    df = pd.DataFrame(rows)
    assert df.custom_id.is_unique and df.custom_id.str.len().max() <= 64
    assert df.static.nunique() == 1, "the cached prefix must be identical for every request"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    df = items()
    if a.collect:
        return collect(df, OUT, all_sealed=False)
    print(df.groupby(["condition", "model"]).size().to_string())
    tok_in = (df.static.str.len() + df.user.str.len()).sum() / CHARS_PER_TOKEN
    usd = tok_in / 1e6 * PRICE_IN + len(df) * 383 / 1e6 * PRICE_OUT
    print(f"{len(df)} texts, ~{tok_in / 1e6:.2f}M input tokens, at most ~${usd:.2f} (Haiku batch price, no cache hits)")
    if a.submit and a.yes:
        submit(df, env()["HAIKU_MODEL_ID"], api_schema(), OUT)
    else:
        print("add --submit --yes to submit")


if __name__ == "__main__":
    main()
