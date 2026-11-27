"""Drive many ScenarioRuns through the OpenRouter Batch API, one batch per protocol step.

All scenarios advance in lockstep: every scenario's current call group (e.g. its four drafts, or
its next turn) goes into one batch; when the batch completes, each scenario advances. A 1-round
condition takes 5 steps (drafts, three turns, aggregator); each step can take up to 24 h.

Resumable and never pays twice:
  batches.jsonl        every submitted batch (id and custom_ids), written before polling
  batch_results.jsonl  every collected result item, keyed by custom_id and the sha256 of its body
On restart, uncollected batches are polled first, and cached results are reused when the request
body is byte-identical. Call records and the summary are written when a scenario finishes.
Failed items are resubmitted up to max_retries times; then the scenario is logged as an error.
"""

import hashlib
import json
import time
from collections import defaultdict
from datetime import datetime, timezone

from client import CallFailed, ModelMismatch
from protocol import ScenarioFailed

TERMINAL = {"completed", "failed", "expired", "cancelled"}
CHUNK = 500
NOT_FOUND_POLLS = 15  # a just-submitted batch can return 404 for a short while


def custom_id(scenario_hash, spec):
    """OpenRouter allows only [A-Za-z0-9_-] in custom_id."""
    return f"{scenario_hash}-{spec['stage']}-{spec['speaker']}-{spec['round']}"


def body_sha(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path, rows):
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class BatchRunner:
    def __init__(self, client, folder, write_done, log=print, poll_s=60, sleep=time.sleep):
        self.client = client
        self.folder = folder
        self.write_done = write_done  # callback(records, summary)
        self.log = log
        self.poll_s = poll_s
        self.sleep = sleep
        self.batches_path = folder / "batches.jsonl"
        self.results_path = folder / "batch_results.jsonl"
        self.cache = defaultdict(list)  # custom_id -> list of result entries, in order
        for e in read_jsonl(self.results_path):
            self.cache[e["custom_id"]].append(e)

    # --- batch I/O ----------------------------------------------------------------------------
    def _collect(self, batch_id, custom_ids, shas, submitted_at):
        """Poll until terminal, then cache one entry per custom_id."""
        not_found = 0
        while True:
            try:
                data = self.client.status(batch_id)
            except CallFailed as e:
                if "HTTP 404" in str(e) and not_found < NOT_FOUND_POLLS:
                    not_found += 1
                    self.log(f"batch {batch_id}: not visible yet (404), waiting")
                elif "HTTP 4" in str(e):
                    raise
                else:  # network or 5xx: the batch keeps running on OpenRouter, so keep polling
                    self.log(f"batch {batch_id}: poll failed ({str(e)[:120]}), retrying")
                self.sleep(self.poll_s)
                continue
            if data["status"] in TERMINAL:
                break
            self.log(f"batch {batch_id}: {data['status']} ({len(custom_ids)} requests)")
            self.sleep(self.poll_s)
        done_at = time.time()
        if data["status"] == "completed":
            self.client.check_batch(data)  # ModelMismatch aborts before anything is cached
        items = {r["custom_id"]: r for r in (data.get("results") or [])}
        entries = []
        for cid in custom_ids:
            item = items.get(cid) or {"error": f"batch {data['status']}, no result for this request"}
            entries.append({"custom_id": cid, "body_sha": shas.get(cid),
                            "batch_id": batch_id, "status": data["status"], "item": item,
                            "batch_model": data.get("model"), "batch_provider": data.get("provider"),
                            "batch_usage": data.get("usage"),  # batch-level is_byok and upstream cost
                            "latency_s": round(done_at - submitted_at, 1),
                            "collected_at": datetime.now(timezone.utc).isoformat()})
        append_jsonl(self.results_path, entries)
        for e in entries:
            self.cache[e["custom_id"]].append(e)
        ok = sum(1 for e in entries if not e["item"].get("error"))
        u = data.get("usage") or {}
        upstream = (u.get("cost_details") or {}).get("upstream_inference_cost")
        self.log(f"batch {batch_id}: {data['status']}, {ok}/{len(entries)} results, "
                 f"is_byok={u.get('is_byok')}, upstream cost ${upstream if upstream is not None else u.get('cost')}")

    def pending_batches(self):
        """Batches submitted in an earlier session but never collected (still running on OpenRouter)."""
        collected = {e["batch_id"] for entries in self.cache.values() for e in entries}
        return [(b["batch_id"], b["body_shas"], b["submitted_at"]) for b in read_jsonl(self.batches_path)
                if b["batch_id"] not in collected]

    def _submit_and_collect(self, items, in_flight=()):
        """Submit every chunk first so they run in parallel, then collect them (and any in-flight
        batches from an earlier session) one by one."""
        submitted = list(in_flight)
        for i in range(0, len(items), CHUNK):
            chunk = items[i:i + CHUNK]
            batch_id = self.client.submit(chunk)
            shas = {cid: body_sha(body) for cid, body in chunk}
            submitted_at = time.time()
            append_jsonl(self.batches_path, [{"batch_id": batch_id, "custom_ids": list(shas), "body_shas": shas,
                                              "submitted_at": submitted_at,
                                              "submitted_iso": datetime.now(timezone.utc).isoformat()}])
            self.log(f"submitted batch {batch_id} with {len(chunk)} requests")
            submitted.append((batch_id, shas, submitted_at))
        for batch_id, shas, submitted_at in submitted:
            self._collect(batch_id, list(shas), shas, submitted_at)

    # --- driving the scenarios ----------------------------------------------------------------
    def _lookup(self, cid, body):
        """(result, None) if a cached success matches this body, (None, n_failures) otherwise."""
        sha = body_sha(body)
        entries = [e for e in self.cache.get(cid, []) if e["body_sha"] == sha]
        failures = [e for e in entries if e["item"].get("error") or not (e["item"].get("response"))]
        for e in entries:
            res, err = self.client.parse_item(e["item"], body)  # ModelMismatch propagates: abort the run
            if res is not None:
                res.update({"batch_id": e["batch_id"], "custom_id": cid, "latency_s": e["latency_s"],
                            "batch_model_reported": e.get("batch_model"),
                            "retries": len(failures), "retry_log": [{"attempt": i, "cause": json.dumps(f["item"].get("error"))[:300]}
                                                                    for i, f in enumerate(failures)]})
                return res, None
        return None, len(entries)

    def run(self, runs):
        in_flight = self.pending_batches()
        for bid, shas, _ in in_flight:
            self.log(f"resuming batch {bid} ({len(shas)} requests)")
        active = {}
        for r in runs:
            active[r] = r.start()
        max_attempts = self.client.shared["max_retries"] + 1
        while active:
            to_submit = []
            progressed = True
            while progressed:  # advance every scenario as far as the cache allows
                progressed = False
                for run, group in list(active.items()):
                    bodies = [self.client.body_for(s["messages"], s["cache_index"]) for s in group]
                    cids = [custom_id(run.scenario["scenario_hash"], s) for s in group]
                    results, missing = [], []
                    for spec, cid, body in zip(group, cids, bodies):
                        res, n_tried = self._lookup(cid, body)
                        if res is not None:
                            results.append(res)
                            continue
                        if n_tried >= max_attempts:
                            errs = [e["item"].get("error") for e in self.cache.get(cid, [])]
                            try:
                                run.fail(spec, f"failed after {n_tried} batch attempts: {json.dumps(errs[-1])[:200]}",
                                         [{"attempt": i, "cause": json.dumps(x)[:300]} for i, x in enumerate(errs)])
                            except ScenarioFailed as e:
                                self._finish_failed(run, str(e))
                            del active[run]
                            missing = None
                            break
                        missing.append((cid, body))
                    if missing is None:
                        continue
                    if missing:
                        to_submit.extend(missing)
                        continue
                    nxt = run.send(results)
                    progressed = True
                    if nxt is None:
                        self.write_done(run.records, run.summary)
                        del active[run]
                    else:
                        active[run] = nxt
            if to_submit or in_flight:
                waiting = {(cid, sha) for _, shas, _ in in_flight for cid, sha in shas.items()}
                fresh = [(cid, body) for cid, body in to_submit if (cid, body_sha(body)) not in waiting]
                self._submit_and_collect(fresh, in_flight)
                in_flight = []

    def _finish_failed(self, run, error):
        summary = {"run_id": run.run_id, "scenario_hash": run.scenario["scenario_hash"], "study": run.meta["study"],
                   "condition": run.condition, "model_key": run.meta["model_key"], "framing": run.meta["framing"],
                   "execution": "batch", "status": "error", "error": error, "n_calls": len(run.records),
                   "cost_usd": round(sum(r["cost_usd"] or 0 for r in run.records), 6)}
        self.write_done(run.records, summary)


__all__ = ["BatchRunner", "ModelMismatch"]
