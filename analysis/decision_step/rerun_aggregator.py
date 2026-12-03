"""Decision step (paper, Appendix C.4): rerun only the aggregator on the stored Neutral (C2) requests.

Drafts and turns are reused verbatim from runs/study1/C2/<model>/calls.jsonl; only the system message changes.
Arms: control (prompts/shared/aggregator_system.txt, unchanged) and bestmin
(prompts/decision_step/aggregator_system_bestmin.txt). Output: runs/decision_step/<arm>/<model>/calls.jsonl,
one record per scenario, appended as calls finish, so an interrupted run resumes where it stopped.

    python analysis/decision_step/rerun_aggregator.py --arm control --model luna --dry-run
    python analysis/decision_step/rerun_aggregator.py --arm bestmin --model luna --limit 5
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/pipeline"))
from client import CallFailed, ModelMismatch, OpenRouterClient  # noqa: E402
from config import MODELS_PATH, Prompt, load_env, load_toml  # noqa: E402
from protocol import cut_off, omitted_modalities, parse_aggregate  # noqa: E402

NATIVE_SONNET = "claude-sonnet-5-5"  # Sonnet is called on the Anthropic API directly (decision 43)


class AnthropicNative:
    """Claude Sonnet 5.5 on the Anthropic API. Thinking off via {"type": "between_tools"} (no tools, so no
    thinking text), the closest match to the OpenRouter run (effort "minimal", 0 reasoning tokens). No seed
    (not supported). No server-side fallback, so every output comes from this model; a refusal is an error."""

    def __init__(self, api_key, max_tokens):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=3)
        self.max_tokens = max_tokens

    def chat(self, messages):
        system = messages[0]["content"]
        rest = [{"role": m["role"], "content": m["content"]} for m in messages[1:]]
        params = {"model": NATIVE_SONNET, "max_tokens": self.max_tokens, "thinking": {"type": "between_tools"}}
        resp = self.client.messages.create(system=system, messages=rest, **params)
        if resp.stop_reason == "refusal":
            raise CallFailed(f"refusal: {resp.stop_details}", [])
        u = resp.usage
        return {"text": "".join(b.text for b in resp.content if b.type == "text"),
                "finish_reason": {"max_tokens": "length"}.get(resp.stop_reason, resp.stop_reason),
                "model_returned": resp.model, "provider_returned": "Anthropic (native)",
                "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                "usage": u.model_dump(), "params_sent": params}

ARMS = {"control": "prompts/shared/aggregator_system.txt",
        "bestmin": "prompts/decision_step/aggregator_system_bestmin.txt",
        "shares": "prompts/decision_step/aggregator_system_bestmin_shares.txt"}
SOURCE = ROOT / "runs/study1/C2"
OUT = ROOT / "runs/decision_step"


def stored_requests(model):
    """Last successful aggregate call per scenario in the frozen Neutral run."""
    last = {}
    with open(SOURCE / model / "calls.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("stage") == "aggregate" and not r.get("error") and r.get("response_text"):
                last[r["scenario_hash"]] = r
    return last


def strip_shares(text):
    """Drop the SHARES line of the `shares` arm; other arms have none."""
    return "\n".join(l for l in text.splitlines() if not l.strip().upper().startswith("SHARES:")).strip()


def done(path):
    if not path.exists():
        return set()
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # a provider error mid-stream is retried; the file stays append-only and readers take the last record
    return {r["scenario_hash"] for r in recs if r.get("finish_reason") != "error"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--model", required=True, choices=["sonnet", "luna", "deepseek"])
    ap.add_argument("--limit", type=int, help="only the first N scenarios (sorted by hash)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="check inputs and estimate cost; no API calls")
    args = ap.parse_args()

    models = load_toml(MODELS_PATH)
    model_cfg, shared = models["agents"][args.model], models["shared_params"]
    control_text = Prompt(ARMS["control"]).format()
    arm_prompt = Prompt(ARMS[args.arm])
    system_text = arm_prompt.format()

    src = stored_requests(args.model)
    for h, r in src.items():
        if r["request_messages"][0]["content"] != control_text:
            sys.exit(f"error: stored system message of {h} differs from {ARMS['control']}")
    out = OUT / args.arm / args.model / "calls.jsonl"
    todo = sorted(h for h in src if h not in done(out))
    if args.limit:
        todo = todo[: args.limit]

    tok_in = sum(src[h]["input_tokens"] or 0 for h in todo)
    tok_out = sum(src[h]["output_tokens"] or 0 for h in todo)
    usd = (tok_in * model_cfg["price_in_per_mtok"] + tok_out * model_cfg["price_out_per_mtok"]) / 1e6
    print(f"{args.arm}/{args.model}: {len(src)} stored scenarios, {len(todo)} to run, "
          f"~{tok_in:,} in / {tok_out:,} out tokens, ~${usd:.2f} at regular price -> {out.relative_to(ROOT)}")
    if args.dry_run or not todo:
        return

    env = load_env()
    if args.model == "sonnet":
        client = AnthropicNative(env["ANTHROPIC_API_KEY"], shared["max_tokens"])
    else:
        client = OpenRouterClient(args.model, model_cfg, shared, env[models["api"]["key_env"]],
                                  models["api"]["base_url"])
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def run(h):
        r = src[h]
        messages = [{"role": "system", "content": system_text}] + r["request_messages"][1:]
        rec = {"scenario_hash": h, "study": "decision_step", "condition": f"C2-{args.arm}", "arm": args.arm,
               "model_key": args.model,
               "model_id": NATIVE_SONNET if args.model == "sonnet" else model_cfg["model_id"], "source_run_id": r["run_id"],
               "proposer_seat": r.get("proposer_seat"), "seat_order": r.get("seat_order"),
               "stage": "aggregate", "speaker": "aggregator", "round": None,
               "prompt_path": arm_prompt.path, "prompt_sha256": arm_prompt.sha256, "request_messages": messages,
               "timestamp": datetime.now(timezone.utc).isoformat()}
        try:
            res = client.chat(messages)
        except ModelMismatch:
            raise
        except Exception as e:  # noqa: BLE001 - logged and retried on the next run
            if not isinstance(e, CallFailed):
                e.retry_log = []
            rec.update({"error": str(e), "retry_log": e.retry_log})
            return rec
        res.pop("request_body", None)
        rec.update({"response_text": res.pop("text"), **res, "error": None})
        settings, parse_ok = parse_aggregate(strip_shares(rec["response_text"]))
        rec.update({"parse_ok": parse_ok and not cut_off(rec), "settings": settings,
                    "omitted": omitted_modalities(settings)})
        return rec

    n_err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out, "a", encoding="utf-8") as f:
        futures = [pool.submit(run, h) for h in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            if rec.get("error"):
                n_err += 1
                print(f"[{rec['scenario_hash']}] failed: {rec['error']}")
                continue  # not written, so a rerun retries it
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if i % 25 == 0:
                print(f"{i}/{len(todo)}")
    print(f"done: {len(todo) - n_err} written, {n_err} failed")


if __name__ == "__main__":
    main()
