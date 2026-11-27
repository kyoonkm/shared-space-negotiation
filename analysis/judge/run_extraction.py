"""Full judge extraction on the native Anthropic Message Batches API (Claude Haiku 5.5), condition-blind.

  python analysis/judge/run_extraction.py                 build requests, print counts and estimated cost (no API calls)
  python analysis/judge/run_extraction.py --submit --yes  submit the batches (API calls, costs money)
  python analysis/judge/run_extraction.py --collect       poll and download finished results

Texts: every draft, discussion turn, aggregator output, and C0 output in runs/study1 and runs/study2 (read only).
Logs go to runs/judge/extract_settings/, append-only (see submit and collect). Results for the 150 hand-coding turns are written to a
separate sealed file and never printed, so they can stay unopened until hand coding is done."""
import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_inputs import ROOT, discussion_before, render_prompt, scenarios, schema, shared_text  # noqa: E402
from loader import load, read_jsonl  # noqa: E402

OUT = ROOT / "runs/judge/extract_settings"
SPLIT = "OCCUPANTS:"           # everything before is identical for every text and is cached
MAX_TOKENS = 2048
CHUNK = 10_000                  # requests per batch (limit 100,000 requests / 256 MB)
PRICE_IN, PRICE_OUT, PRICE_CACHE_READ, PRICE_CACHE_WRITE = 0.05, 0.25, 0.01, 0.0625  # Haiku 5.5 Batch, USD / MTok
CHARS_PER_TOKEN = 2.716         # measured on the Sonnet 5.5 logs (estimate_extraction.py)


def env():
    vals = {}
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def api_schema():
    s = schema()
    s.pop("$schema", None)
    s.pop("title", None)
    return s


def items():
    """One item per text: custom_id, metadata, and the rendered prompt split into a cached and a varying part."""
    calls = load()
    scen = scenarios()
    out = []
    for (cond, model, h), g in calls.groupby(["condition", "model_key", "scenario_hash"]):
        sc = scen[h]
        if cond == "C0":
            c = g.iloc[0]
            out.append(("final", c, render_prompt(sc, None, "Final setting", c.response_text)))
            continue
        for _, c in g[g.stage == "draft"].iterrows():
            out.append(("draft", c, render_prompt(sc, None, f"Person {c.speaker[1:]}", shared_text(c))))
        for idx, c in g[g.stage == "turn"].iterrows():
            out.append(("turn", c, render_prompt(sc, discussion_before(g, idx), f"Person {c.speaker[1:]}", shared_text(c))))
        a = g[g.stage == "aggregate"].iloc[0]
        out.append(("final", a, render_prompt(sc, None, "Final setting", a.response_text)))
    rows = []
    for kind, c, prompt in out:
        rnd = "x" if pd.isna(c["round"]) else str(int(c["round"]))
        cid = f"{c.condition}_{c.model_key}_{c.scenario_hash}_{c.stage}_{c.speaker}_{rnd}"
        static, rest = prompt.split(SPLIT, 1)
        rows.append({"custom_id": cid, "text_type": {"single_agent": "c0_output", "aggregate": "aggregator_output"}.get(c.stage, c.stage),
                     "study": c.study, "condition": c.condition, "model": c.model_key, "scenario_hash": c.scenario_hash,
                     "stage": c.stage, "speaker": c.speaker, "round": None if rnd == "x" else int(rnd),
                     "source_run_id": c.run_id, "static": static, "user": SPLIT + rest})
    df = pd.DataFrame(rows)
    assert df.custom_id.is_unique and df.custom_id.str.len().max() <= 64
    assert df.static.nunique() == 1, "the cached prefix must be identical for every request"
    return df


def params(row, model_id, sch):
    return {"model": model_id, "max_tokens": MAX_TOKENS, "thinking": {"type": "disabled"},
            "system": [{"type": "text", "text": row.static, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": row.user}],
            "output_config": {"format": {"type": "json_schema", "schema": sch}}}


def sealed_ids(df, check=True):
    key = pd.read_csv(ROOT / "data/hand_coding/sample_150_key.csv")
    ids = {f"{r.condition}_{r.model}_{r.scenario_hash}_turn_{r.speaker}_{int(r['round'])}" for _, r in key.iterrows()}
    assert not check or ids <= set(df.custom_id), "hand-coding turns missing from the request set"
    return ids


def estimate(df, sch):
    n = len(df)
    tok = lambda s: len(s) / CHARS_PER_TOKEN
    static_t = tok(df.static.iloc[0])
    user_t = df.user.map(tok).sum()
    schema_t = tok(json.dumps(sch))
    out_lo, out_hi = 280, 383          # per text, from estimate_extraction.py (compact JSON bounds)
    n_batches = -(-n // CHUNK)
    no_cache_in = (static_t * n + user_t) / 1e6 * PRICE_IN
    cache_in = (static_t * n_batches) / 1e6 * PRICE_CACHE_WRITE + (static_t * (n - n_batches)) / 1e6 * PRICE_CACHE_READ \
        + user_t / 1e6 * PRICE_IN
    print(f"texts: {n} in {n_batches} batches of up to {CHUNK}; sealed hand-coding turns: {len(sealed_ids(df))}")
    print(df.pivot_table(index=["condition", "model"], columns="text_type", values="custom_id",
                         aggfunc="count", fill_value=0).to_string())
    print(f"input tokens (est.): cached prefix {static_t:.0f}/text, varying part {user_t / 1e6:.2f}M total; "
          f"output schema text {schema_t:.0f} tokens (how the API counts it is not known offline)")
    for label, o in [("low", out_lo), ("high", out_hi)]:
        out_cost = n * o / 1e6 * PRICE_OUT
        print(f"cost, {label} output ({o} tok/text, {n * o / 1e6:.1f}M): "
              f"no cache hits ${no_cache_in + out_cost:,.2f}; all prefix reads hit ${cache_in + out_cost:,.2f}")


def pilot_sample(df, n):
    """n texts, none from the hand-coding sample, spread over text types, conditions, and models (seed 42)."""
    pool = df[~df.custom_id.isin(sealed_ids(df))]
    strata = pool.groupby(["text_type", "condition", "model"]).custom_id.apply(list).to_dict()
    rng = random.Random(42)
    keys = sorted(strata)
    rng.shuffle(keys)
    keys = sorted(keys, key=lambda k: ["draft", "turn", "aggregator_output", "c0_output"].index(k[0]))
    by_type = {}
    for k in keys:
        by_type.setdefault(k[0], []).append(k)
    picked, i = [], 0
    while len(picked) < n:
        for t in by_type:
            if i < len(by_type[t]) and len(picked) < n:
                picked.append(rng.choice(sorted(strata[by_type[t][i]])))
        i += 1
    return df[df.custom_id.isin(picked)]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def append(path, recs):
    """Logs are append-only: opened in "a" mode only, never rewritten."""
    with open(path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def logged(path, field="custom_id"):
    return {r[field] for r in read_jsonl(path)} if path.exists() else set()


def submit(df, model_id, sch, out=OUT):
    """Submit in chunks. Logged per request (requests.jsonl): custom_id, batch_id, metadata, the varying user
    message, and the sha256 of the full request params. The parts identical for every request (system prompt,
    output schema, settings) are logged once in request_template.jsonl with their sha256, so every request can
    be rebuilt exactly. A custom_id already in requests.jsonl is never submitted again."""
    import anthropic
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic(api_key=env()["ANTHROPIC_API_KEY"])
    out.mkdir(parents=True, exist_ok=True)
    fixed = {k: v for k, v in params(df.iloc[0], model_id, sch).items() if k != "messages"}
    if sha(fixed) not in logged(out / "request_template.jsonl", "template_sha256"):
        append(out / "request_template.jsonl", [{"template_sha256": sha(fixed), "params_without_messages": fixed,
                                                 "logged_at": datetime.now(timezone.utc).isoformat()}])
    todo = df[~df.custom_id.isin(logged(out / "requests.jsonl"))]
    for i in range(0, len(todo), CHUNK):
        part = todo.iloc[i:i + CHUNK]
        reqs = [(r, params(r, model_id, sch)) for r in part.itertuples()]
        b = client.messages.batches.create(requests=[Request(custom_id=r.custom_id, params=p) for r, p in reqs])
        now = datetime.now(timezone.utc).isoformat()
        append(out / "batches.jsonl", [{"batch_id": b.id, "n": len(part), "model": model_id, "submitted_at": now,
                                        "template_sha256": sha(fixed)}])
        append(out / "requests.jsonl", [{
            "custom_id": r.custom_id, "batch_id": b.id, "submitted_at": now, "text_type": r.text_type,
            "study": r.study, "condition": r.condition, "model": r.model, "scenario_hash": r.scenario_hash,
            "stage": r.stage, "speaker": r.speaker, "round": r.round, "source_run_id": r.source_run_id,
            "template_sha256": sha(fixed), "params_sha256": sha(p), "messages": p["messages"]} for r, p in reqs])
        print(f"{b.id}: {len(part)} requests")


def collect(df, out=OUT, all_sealed=False):
    """Download ended batches. Logged per response (responses.jsonl, or sealed_hand150.jsonl for the hand-coding
    turns): custom_id, batch_id, result type, model returned, stop reason, usage (all token fields), and the text."""
    import anthropic
    client = anthropic.Anthropic(api_key=env()["ANTHROPIC_API_KEY"])
    sealed = set(df.custom_id) if all_sealed else sealed_ids(df, check=False)
    have = logged(out / "responses.jsonl") | logged(out / "sealed_hand150.jsonl")
    for b in read_jsonl(out / "batches.jsonl"):
        st = client.messages.batches.retrieve(b["batch_id"])
        if st.processing_status != "ended":
            print(f"{b['batch_id']}: {st.processing_status} {st.request_counts}")
            continue
        main_recs, sealed_recs, n = [], [], {"succeeded": 0, "other": 0}
        for r in client.messages.batches.results(b["batch_id"]):
            if r.custom_id in have:
                continue
            rec = {"custom_id": r.custom_id, "batch_id": b["batch_id"], "result_type": r.result.type,
                   "collected_at": datetime.now(timezone.utc).isoformat()}
            if r.result.type == "succeeded":
                m = r.result.message
                rec |= {"message_id": m.id, "model_returned": m.model, "stop_reason": m.stop_reason,
                        "usage": m.usage.model_dump(mode="json"),
                        "text": next((x.text for x in m.content if x.type == "text"), None)}
                n["succeeded"] += 1
            else:
                rec["error"] = r.result.model_dump(mode="json")
                n["other"] += 1
            (sealed_recs if r.custom_id in sealed else main_recs).append(rec)
        append(out / "responses.jsonl", main_recs)
        append(out / "sealed_hand150.jsonl", sealed_recs)
        print(f"{b['batch_id']}: collected {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--pilot", type=int, default=0, help="submit/collect a pilot of N texts (no hand-coding turns)")
    ap.add_argument("--pilot-dir", default="extract_settings_pilot", help="folder under runs/judge/ for the pilot logs")
    ap.add_argument("--pilot-ids", help="CSV with a custom_id column: use these texts instead of the random pilot sample")
    ap.add_argument("--out", default="extract_settings", help="folder under runs/judge/ for the full-run logs")
    ap.add_argument("--retest-out", default="extract_settings_retest150", help="folder under runs/judge/ for the retest logs")
    ap.add_argument("--retest", action="store_true",
                    help="judge test-retest: the 150 sealed hand-coding turns again, as new requests (custom_id + _retest); "
                         "logged in runs/judge/extract_settings_retest150/, every result sealed")
    a = ap.parse_args()
    model_id = env()["HAIKU_MODEL_ID"]
    sch = api_schema()
    df = items()
    if a.retest:
        rdf = df[df.custom_id.isin(sealed_ids(df))].copy()
        rdf["custom_id"] = rdf.custom_id + "_retest"
        assert len(rdf) == 150 and rdf.custom_id.str.len().max() <= 64
        rout = ROOT / "runs/judge" / a.retest_out
        if a.collect:
            return collect(rdf, rout, all_sealed=True)
        if a.submit and a.yes:
            submit(rdf, model_id, sch, rout)
        else:
            print(f"retest: {len(rdf)} sealed turns; add --submit --yes to submit")
        return
    if a.pilot or a.pilot_ids:
        if a.pilot_ids:
            pdf = df[df.custom_id.isin(pd.read_csv(a.pilot_ids).custom_id)]
            assert not set(pdf.custom_id) & sealed_ids(df), "hand-coding turns are never piloted"
        else:
            pdf = pilot_sample(df, a.pilot)
        pout = ROOT / "runs/judge" / a.pilot_dir
        if a.collect:
            return collect(pdf, pout)
        print(pdf.groupby(["text_type", "condition", "model"]).size().to_string())
        if a.submit and a.yes:
            submit(pdf, model_id, sch, pout)
        return
    out = ROOT / "runs/judge" / a.out
    if a.collect:
        return collect(df, out)
    estimate(df, sch)
    print(f"model: {model_id} (native Anthropic API, Message Batches); thinking disabled; max_tokens {MAX_TOKENS}")
    if a.submit:
        if not a.yes:
            sys.exit("refusing to submit without --yes")
        submit(df, model_id, sch, out)


if __name__ == "__main__":
    main()
