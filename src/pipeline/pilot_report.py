"""Check pilot runs against the pass criteria in configs/conditions.toml (stdlib only).

    python src/pipeline/pilot_report.py [--tag pilot] [--study study2|robustness]

For Study 2 it also prints the manipulation check: the share of drafts and turns that refer to
the relationship between occupants, per arm.
"""

import argparse
import json
import re
from collections import Counter

from config import CONDITIONS_PATH, MODELS_PATH, ROOT, load_toml

# Manipulation check for Study 2: words an agent would use when it takes up the relationship framing.
RELATIONSHIP_TERMS = re.compile(
    r"\b(famil(y|ies)|strangers?|shared ride|booked|won'?t meet|not meet again|never see|live together|"
    r"rest of the day|household|relatives?|mom|mum|dad|mother|father|parents?|kids?|child(ren)?|sons?|daughters?|"
    r"wife|husband|spouse|partner|sister|brother|siblings?|grandm\w*|grandp\w*|aunt|uncle|cousin|"
    r"co-?passengers?|fellow (riders?|passengers?))\b", re.I)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--study", choices=["study1", "study2", "robustness"], default="study1")
    args = ap.parse_args(argv)
    crit = load_toml(CONDITIONS_PATH)["pilot"]
    if args.study in ("study2", "robustness"):
        crit = {**crit, **crit[args.study]}
    agents = load_toml(MODELS_PATH)["agents"]
    base = ROOT / "runs" / args.tag
    failures = []

    for cond in crit["conditions"]:
        for model in crit["models"]:
            folder = base / cond / model
            summaries = load_jsonl(folder / "scenarios.jsonl")
            calls = load_jsonl(folder / "calls.jsonl")
            if not summaries:
                print(f"{cond} {model}: no runs")
                failures.append(f"{cond} {model}: no runs")
                continue
            latest = {s["scenario_hash"]: s for s in summaries}
            ok = [s for s in latest.values() if s["status"] == "ok"]
            errors = len(latest) - len(ok)
            parse = sum(s["parse_ok"] for s in ok) / max(len(ok), 1)
            templates = sum(s["template_phrases"] for s in ok)
            rate_limits = sum("HTTP 429" in (r.get("cause") or "") for c in calls for r in (c.get("retry_log") or []))
            truncated = sum(c.get("finish_reason") == "length" for c in calls)
            empty = sum(not c.get("response_text") for c in calls if not c.get("error"))
            self_labels = sum(bool(re.match(r"^\s*\**\s*Person [1-4]\s*\**\s*:", c.get("transcript_text") or ""))
                              for c in calls if c["stage"] == "turn")
            words = {}
            for c in calls:
                words.setdefault(c["stage"], []).append(c.get("response_words") or 0)
            inp = sum(c.get("input_tokens") or 0 for c in calls)
            cached = sum(((c.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for c in calls)
            cost = sum(c.get("cost_usd") or 0 for c in calls)

            line = (f"{cond} {model:8} scenarios {len(ok)}/{len(latest)} ok | parse {parse:.0%} | templates {templates} | "
                    f"429s {rate_limits} | truncated {truncated} | empty {empty} | self-labels {self_labels} | "
                    f"cached {cached / max(inp, 1):.0%} | ${cost:.3f}")
            print(line)
            print("    words mean/max: " + ", ".join(f"{k} {sum(v) / len(v):.0f}/{max(v)}" for k, v in words.items()))
            if cond.startswith("S2"):
                agent_calls = [c for c in calls if c["stage"] in ("draft", "turn") and c.get("response_text")]
                for stage in ("draft", "turn"):
                    texts = [c.get("transcript_text") or c["response_text"] for c in agent_calls if c["stage"] == stage]
                    hits = sum(bool(RELATIONSHIP_TERMS.search(x)) for x in texts)
                    print(f"    relationship mentions in {stage}s: {hits}/{len(texts)} ({hits / max(len(texts), 1):.0%})")
                with_any = sum(any(RELATIONSHIP_TERMS.search(c.get("transcript_text") or c["response_text"])
                                   for c in agent_calls if c["scenario_hash"] == h) for h in latest)
                print(f"    scenarios with any mention: {with_any}/{len(latest)}")
            if cond == "C3":
                rounds = Counter(s["rounds_run"] for s in ok)
                invalid = sum(s["probe_invalid"] for s in ok)
                agreed = sum(bool(s["agreed_within_max_rounds"]) for s in ok)
                print(f"    C3 rounds {dict(sorted(rounds.items()))} | stopped early {sum(s['stopped_early'] for s in ok)} | "
                      f"agreed within 3 {agreed}/{len(ok)} | invalid probes {invalid}")
                if invalid:
                    failures.append(f"{cond} {model}: {invalid} probe answers were not a clean yes/no")
                if crit["c3_early_stop_works"] and not any(s["stopped_early"] for s in ok):
                    failures.append(f"{cond} {model}: no scenario stopped early")
            if cond == "C0s":
                cfg = agents[model]
                returned_ok = {cfg["model_id"], *cfg.get("model_returned_ok", [])}
                mismatch = sum(1 for c in calls if c.get("response_text") and
                               (c.get("model_returned") not in returned_ok or c.get("provider_returned") != cfg["provider_name"]))
                four = sum(bool(s.get("four_drafts")) for s in ok)
                marker = sum(bool(s.get("final_marker")) for s in ok)
                leaks = sum(len(s.get("draft_leaks") or []) for s in ok)
                omitted = sum(len(s.get("omitted") or []) for s in ok)
                dwords = [w for s in ok for w in (s.get("draft_words") or {}).values()]
                protected = sum(bool(s.get("protected_seat")) for s in ok)
                print(f"    C0s four drafts {four}/{len(ok)} | FINAL SETTING line {marker}/{len(ok)} | "
                      f"omitted modalities {omitted} | drafts with leakage {leaks}/{4 * len(ok)} (reported, not gated) | "
                      f"draft words mean/max {sum(dwords) / max(len(dwords), 1):.0f}/{max(dwords, default=0)} | "
                      f"protected scenarios {protected} | model/provider mismatches {mismatch}")
                if len(ok) < crit["n_scenarios"]:
                    failures.append(f"{cond} {model}: {len(ok)}/{crit['n_scenarios']} scenarios ok")
                if four < len(ok):
                    failures.append(f"{cond} {model}: {len(ok) - four} responses without exactly four drafts")
                if mismatch:
                    failures.append(f"{cond} {model}: {mismatch} calls with another model or provider")
            if errors:
                failures.append(f"{cond} {model}: {errors} scenarios failed")
            if parse < crit["parse_success_min"]:
                failures.append(f"{cond} {model}: parse {parse:.0%} < {crit['parse_success_min']:.0%}")
            if cond != "C1" and templates > crit["template_phrases_in_neutral"]:
                failures.append(f"{cond} {model}: {templates} template phrases in neutral outputs")
            if rate_limits > crit["rate_limit_errors"]:
                failures.append(f"{cond} {model}: {rate_limits} rate-limit errors")
            if self_labels:
                failures.append(f"{cond} {model}: {self_labels} turns still start with a Person label")

    print("\nPASS" if not failures else "\nFAIL:\n  " + "\n  ".join(failures))


if __name__ == "__main__":
    main()
