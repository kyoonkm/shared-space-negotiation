"""Judge each Kinetics-700 class name with Claude Haiku 5.5.

One request per label, forced tool call, response validated in code. Writes an append-only
judgment log and regenerates the review CSV from it. Standard library only.

    python src/data/filter_kinetics.py --dry-run
    python src/data/filter_kinetics.py --limit 20
    python src/data/filter_kinetics.py
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABELS_PATH = ROOT / "data/external/kinetics700_classes.txt"
PROMPT_PATH = ROOT / "prompts/judge/kinetics_filter.txt"
ENV_PATH = ROOT / ".env"
JUDGMENTS_PATH = ROOT / "data/derived/kinetics700_judgments.jsonl"
REVIEW_PATH = ROOT / "data/derived/kinetics700_review.csv"

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
EXPECTED_LABELS = 700
MAX_TOKENS = 512
MAX_RETRIES = 3
BACKOFF_BASE_S = 2.0
CONCURRENCY = 8
TIMEOUT_S = 60
CONFIRM_ABOVE = 100

# USD per million tokens, Claude Haiku 5.5, prompts up to 100K tokens.
PRICE_IN_PER_MTOK = 0.10
PRICE_OUT_PER_MTOK = 0.50
# Local estimate only (no count_tokens call): ~3 chars per token is conservative for English on
# the Haiku 5.5 tokenizer, plus a fixed allowance for the API's tool-use scaffolding.
CHARS_PER_TOKEN = 3.0
TOOL_OVERHEAD_TOKENS = 400
EST_OUTPUT_TOKENS = 120

DECISIONS = ("yes", "no", "uncertain")
TOOL_NAME = "record_judgment"
TOOL = {
    "name": TOOL_NAME,
    "description": "Record the judgment for one activity label.",
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "label": {"type": "string", "description": "The label exactly as given."},
            "decision": {"type": "string", "enum": list(DECISIONS)},
            "reason": {"type": "string", "description": "At most 20 words."},
            "normalized_phrase": {
                "type": "string",
                "description": "Lowercase gerund phrase, at most 5 words; empty if decision is no.",
            },
        },
        "required": ["label", "decision", "reason", "normalized_phrase"],
        "additionalProperties": False,
    },
}
# temperature is omitted: Haiku 5.5 rejects any value other than the default (1) with a 400.
# Forced tool_choice skips thinking on Haiku 5.5; thinking is also disabled explicitly.
PARAMS = {
    "max_tokens": MAX_TOKENS,
    "temperature": "omitted (Haiku 5.5 accepts only the default)",
    "thinking": {"type": "disabled"},
    "tool_choice": {"type": "tool", "name": TOOL_NAME},
    "strict_tool": True,
    "max_retries": MAX_RETRIES,
}

REVIEW_COLUMNS = [
    "label", "decision", "reason", "normalized_phrase",
    "human_decision", "human_phrase", "human_protected", "human_note",
]
HUMAN_COLUMNS = ("human_decision", "human_phrase", "human_protected", "human_note")
# Review order: yes, uncertain, error (so failures are seen), then no; alphabetical within each.
REVIEW_ORDER = {"yes": 0, "uncertain": 1, "error": 2, "no": 3}


class ValidationError(Exception):
    pass


def load_labels(path=LABELS_PATH):
    labels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(labels) != EXPECTED_LABELS:
        sys.exit(f"error: {path} has {len(labels)} labels, expected {EXPECTED_LABELS}")
    dupes = sorted({x for x in labels if labels.count(x) > 1})
    if dupes:
        sys.exit(f"error: duplicate labels in {path}: {dupes}")
    return labels


def load_env(path=ENV_PATH):
    env = {}
    if not path.exists():
        return env
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def build_body(model_id, system_prompt, label):
    return {
        "model": model_id,
        "max_tokens": MAX_TOKENS,
        "system": system_prompt,
        "thinking": PARAMS["thinking"],
        "tools": [TOOL],
        "tool_choice": PARAMS["tool_choice"],
        "messages": [{"role": "user", "content": f"Activity label: {label}"}],
    }


def build_headers(api_key):
    return {"x-api-key": api_key, "anthropic-version": API_VERSION, "content-type": "application/json"}


def post_json(url, headers, body, timeout=TIMEOUT_S):
    """POST JSON and return (status, headers, parsed body). Raises urllib errors."""
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))


def validate(tool_input, label):
    """Check a tool input against the record schema and the rules the schema cannot express."""
    if not isinstance(tool_input, dict):
        raise ValidationError("tool input is not an object")
    expected = set(TOOL["input_schema"]["required"])
    if set(tool_input) != expected:
        raise ValidationError(f"fields {sorted(tool_input)} != {sorted(expected)}")
    if tool_input["label"].strip() != label:
        raise ValidationError(f"label echo {tool_input['label']!r} != {label!r}")
    decision = tool_input["decision"]
    if decision not in DECISIONS:
        raise ValidationError(f"decision {decision!r}")
    reason = tool_input["reason"]
    if not isinstance(reason, str) or not reason.strip() or len(reason.split()) > 20:
        raise ValidationError("reason must be 1-20 words")
    phrase = tool_input["normalized_phrase"]
    if not isinstance(phrase, str):
        raise ValidationError("normalized_phrase is not a string")
    if decision == "no":
        if phrase.strip():
            raise ValidationError("normalized_phrase must be empty when decision is no")
    else:
        if not phrase.strip() or len(phrase.split()) > 5 or phrase != phrase.lower():
            raise ValidationError("normalized_phrase must be 1-5 lowercase words")
    return {
        "label": label,
        "decision": decision,
        "reason": reason.strip(),
        "normalized_phrase": phrase.strip(),
    }


def extract_tool_input(response):
    stop = response.get("stop_reason")
    if stop != "tool_use":
        raise ValidationError(f"stop_reason {stop!r}")
    blocks = [b for b in response.get("content", []) if b.get("type") == "tool_use"]
    if len(blocks) != 1 or blocks[0].get("name") != TOOL_NAME:
        raise ValidationError(f"expected one {TOOL_NAME} call, got {[b.get('name') for b in blocks]}")
    return blocks[0].get("input")


def retry_delay(attempt, retry_after=None):
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            pass
    return BACKOFF_BASE_S * 2 ** attempt + random.uniform(0, 1)


def judge(label, model_id, system_prompt, prompt_hash, api_key, post=post_json, sleep=time.sleep, log=print):
    """Judge one label. Retries API errors and invalid responses up to MAX_RETRIES times."""
    body = build_body(model_id, system_prompt, label)
    headers = build_headers(api_key)
    retry_log = []
    in_tok = out_tok = 0
    raw_input = None
    record = None
    start = time.monotonic()
    for attempt in range(MAX_RETRIES + 1):
        cause = None
        retry_after = None
        try:
            _, _, response = post(API_URL, headers, body)
            usage = response.get("usage", {})
            in_tok += usage.get("input_tokens", 0)
            out_tok += usage.get("output_tokens", 0)
            raw_input = extract_tool_input(response)
            record = validate(raw_input, label)
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code != 429 and e.code < 500:
                cause = f"HTTP {e.code} (not retryable): {detail}"
                retry_log.append({"attempt": attempt, "cause": cause})
                break
            cause = f"HTTP {e.code}: {detail}"
            retry_after = e.headers.get("retry-after") if e.headers else None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            cause = f"network: {e}"
        except ValidationError as e:
            cause = f"invalid: {e}"
        retry_log.append({"attempt": attempt, "cause": cause})
        if attempt < MAX_RETRIES:
            delay = retry_delay(attempt, retry_after)
            log(f"retry {attempt + 1}/{MAX_RETRIES} for {label!r} in {delay:.1f}s: {cause}")
            sleep(delay)
    if record is None:
        record = {"label": label, "decision": "error", "reason": retry_log[-1]["cause"][:200],
                  "normalized_phrase": ""}
    return {
        **record,
        "model_id": model_id,
        "prompt_sha256": prompt_hash,
        "params": PARAMS,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_s": round(time.monotonic() - start, 3),
        "retries": len(retry_log) if record["decision"] != "error" else max(len(retry_log) - 1, 0),
        "retry_log": retry_log,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_tool_input": raw_input,
    }


def read_judgments(path=JUDGMENTS_PATH):
    """Latest record per label (later lines win, so a re-judged error replaces the old one)."""
    latest = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                latest[rec["label"]] = rec
    return latest


def review_rows(judgments):
    rows = [{
        "label": r["label"],
        "decision": r["decision"],
        "reason": r["reason"],
        "normalized_phrase": r["normalized_phrase"],
        "human_decision": "", "human_phrase": "", "human_protected": "", "human_note": "",
    } for r in judgments.values()]
    rows.sort(key=lambda r: (REVIEW_ORDER[r["decision"]], r["label"]))
    return rows


def has_human_edits(path):
    if not path.exists():
        return False
    with path.open(newline="", encoding="utf-8") as f:
        return any(any((row.get(c) or "").strip() for c in HUMAN_COLUMNS) for row in csv.DictReader(f))


def write_review(judgments, path=REVIEW_PATH):
    """Write the review CSV; never overwrite one that already has human edits."""
    if has_human_edits(path):
        original, path = path, path.with_name(path.stem + ".new.csv")
        print(f"note: {original.name} has human edits; wrote {path.name} instead")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(review_rows(judgments))
    return path


def estimate_tokens(body):
    return int(len(json.dumps(body)) / CHARS_PER_TOKEN) + TOOL_OVERHEAD_TOKENS


def estimate_cost(bodies):
    tokens_in = sum(estimate_tokens(b) for b in bodies)
    tokens_out = EST_OUTPUT_TOKENS * len(bodies)
    usd = tokens_in / 1e6 * PRICE_IN_PER_MTOK + tokens_out / 1e6 * PRICE_OUT_PER_MTOK
    return tokens_in, tokens_out, usd


def print_counts(judgments):
    counts = {d: 0 for d in ("yes", "uncertain", "no", "error")}
    for r in judgments.values():
        counts[r["decision"]] += 1
    print(f"judged {len(judgments)}/{EXPECTED_LABELS}: " + " / ".join(f"{k} {v}" for k, v in counts.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print calls, cost estimate, and 3 requests; no API calls")
    ap.add_argument("--limit", type=int, help="judge only the first N labels")
    args = ap.parse_args(argv)

    labels = load_labels()
    env = load_env()
    model_id = env.get("HAIKU_MODEL_ID", "").strip()
    if not model_id:
        sys.exit("error: HAIKU_MODEL_ID is not set in .env. Set it to a dated Claude Haiku 5.5 model ID.")
    api_key = env.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key and not args.dry_run:
        sys.exit("error: ANTHROPIC_API_KEY is not set in .env")

    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    prompt_hash = hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()

    targets = labels[: args.limit] if args.limit else labels
    done = {k for k, r in read_judgments().items() if r["decision"] != "error"}
    todo = [x for x in targets if x not in done]
    bodies = [build_body(model_id, system_prompt, x) for x in todo]
    tokens_in, tokens_out, usd = estimate_cost(bodies)

    print(f"model: {model_id}")
    print(f"prompt: {PROMPT_PATH.relative_to(ROOT)} sha256={prompt_hash}")
    print(f"labels: {len(targets)} selected, {len(targets) - len(todo)} already judged, {len(todo)} calls to make")
    print(f"estimated cost (local heuristic, not count_tokens): ~{tokens_in:,} input + ~{tokens_out:,} output "
          f"tokens = ${usd:.4f} (before retries)")

    if args.dry_run:
        masked = {**build_headers(api_key), "x-api-key": "***"}
        for body in bodies[:3]:
            print(f"\nPOST {API_URL}\nheaders: {json.dumps(masked)}\nbody: {json.dumps(body, indent=2)}")
        return

    if not todo:
        print("nothing to do")
    else:
        if len(todo) > CONFIRM_ABOVE:
            try:
                answer = input(f"Run {len(todo)} calls for about ${usd:.4f}? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() != "y":
                sys.exit("aborted")

        JUDGMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        lock = threading.Lock()
        progress = [0]

        def run(label):
            rec = judge(label, model_id, system_prompt, prompt_hash, api_key)
            with lock, JUDGMENTS_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                progress[0] += 1
                if progress[0] % 50 == 0 or progress[0] == len(todo):
                    print(f"{progress[0]}/{len(todo)} done")

        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            list(pool.map(run, todo))

    judgments = read_judgments()
    path = write_review(judgments)
    print(f"review CSV: {path.relative_to(ROOT)}")
    print_counts(judgments)


if __name__ == "__main__":
    main()
