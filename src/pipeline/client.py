"""OpenRouter clients used for every agent model (stdlib only).

Every model gets the same request body; only the model ID, the pinned provider, and (Sonnet only)
the reasoning setting differ. Retries (429, 5xx, network) use the same limit and backoff for every
model and are all logged. Every response is checked against the configured model and provider;
a mismatch aborts the run (ModelMismatch), it is never retried or ignored.

OpenRouterClient: regular chat completions, one call at a time.
BatchClient: OpenRouter Batch API (POST/GET /batches), 24 h window, half price, results inline.
"""

import json
import random
import threading
import time
import urllib.error
import urllib.request

PARAM_KEYS = ("max_tokens", "seed")


class CallFailed(Exception):
    def __init__(self, message, retry_log):
        super().__init__(message)
        self.retry_log = retry_log


class ModelMismatch(Exception):
    """The response came from a different model or provider than configured. Never retried."""


def effective_reasoning(model_cfg, shared):
    """Shared reasoning setting unless the model has an override (Sonnet 5.5 cannot turn it off)."""
    return model_cfg.get("reasoning", shared["reasoning"])


def request_body(model_cfg, shared, messages, batch=False):
    """The exact body sent to OpenRouter. Kept in one place so all models are called identically.
    In a batch, model and provider are set once at batch level, so the per-request body omits them."""
    body = {"messages": messages, **{k: shared[k] for k in PARAM_KEYS},
            "reasoning": effective_reasoning(model_cfg, shared), "usage": {"include": True}}
    if not batch:
        body = {"model": model_cfg["model_id"], **body,
                "provider": {"order": [model_cfg["provider"]], "allow_fallbacks": False}}
    return body


def params_sent(body):
    return {k: v for k, v in body.items() if k != "messages"}


def mark_cache(messages, index, cache_control):
    """Return a copy of messages with a cache marker on messages[index] (content as text parts)."""
    out = [dict(m) for m in messages]
    content = out[index]["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    content = [dict(part) for part in content]
    content[-1]["cache_control"] = cache_control
    out[index]["content"] = content
    return out


def cost_usd(usage):
    """Model cost of a call. Under BYOK usage.cost is only OpenRouter's fee, so prefer the upstream cost."""
    details = usage.get("cost_details") or {}
    upstream = details.get("upstream_inference_cost")
    return upstream if upstream is not None else usage.get("cost")


def check_identity(data, model_cfg):
    """Fail loudly if the response names a model or provider other than the configured ones."""
    allowed_models = {model_cfg["model_id"], model_cfg.get("batch_model_id", ""),
                      *model_cfg.get("model_returned_ok", [])} - {""}
    model, provider = data.get("model"), data.get("provider")
    if model not in allowed_models:
        raise ModelMismatch(f"model {model!r} not in {sorted(allowed_models)}")
    if provider != model_cfg["provider_name"]:
        raise ModelMismatch(f"provider {provider!r} != {model_cfg['provider_name']!r}")


def parse_completion(data, model_cfg, body):
    """Turn one chat-completion response into the result dict the protocol logs."""
    if "choices" not in data:
        raise ValueError(f"no choices in response: {json.dumps(data)[:300]}")
    check_identity(data, model_cfg)
    choice = data["choices"][0]
    message = choice.get("message") or {}
    usage = data.get("usage") or {}
    return {
        "text": message.get("content") or "",
        "reasoning_text": message.get("reasoning"),
        "finish_reason": choice.get("finish_reason"),
        "model_returned": data.get("model"),
        "provider_returned": data.get("provider"),
        "usage": usage,
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost_usd": cost_usd(usage),
        "params_sent": params_sent(body),
        "request_body": body,
    }


def http_json(method, url, api_key, body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def with_retries(fn, shared, log, label, sleep=time.sleep):
    """Run fn() with the shared retry policy. Returns (value, attempt, retry_log)."""
    retry_log = []
    for attempt in range(shared["max_retries"] + 1):
        retry_after = None
        try:
            return fn(), attempt, retry_log
        except urllib.error.HTTPError as e:
            cause = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
            if e.code != 429 and e.code < 500:
                retry_log.append({"attempt": attempt, "cause": cause})
                raise CallFailed(cause, retry_log)
            retry_after = e.headers.get("retry-after") if e.headers else None
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError) as e:
            cause = f"{type(e).__name__}: {e}"
        retry_log.append({"attempt": attempt, "cause": cause})
        if attempt < shared["max_retries"]:
            delay = (float(retry_after) if retry_after else shared["retry_backoff_s"] * 2 ** attempt) + random.uniform(0, 1)
            log(f"[{label}] retry {attempt + 1}/{shared['max_retries']} in {delay:.1f}s: {cause}")
            sleep(delay)
    raise CallFailed(retry_log[-1]["cause"], retry_log)


class RateLimiter:
    """Spaces requests to at most `rpm` per minute across all threads (provider caps on new accounts).
    Only the timing changes, never the request."""

    def __init__(self, rpm, clock=time.monotonic, sleep=time.sleep):
        self.interval = 60.0 / rpm
        self.clock, self.sleep = clock, sleep
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self):
        with self.lock:
            now = self.clock()
            at = max(now, self.next_at)
            self.next_at = at + self.interval
        if at > now:
            self.sleep(at - now)


class OpenRouterClient:
    def __init__(self, model_key, model_cfg, shared, api_key, base_url, post=None, sleep=time.sleep, log=print):
        self.model_key = model_key
        self.model_cfg = model_cfg
        self.shared = shared
        self.api_key = api_key
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.post = post or (lambda body: http_json("POST", self.url, self.api_key, body, self.shared["timeout_s"]))
        self.sleep = sleep
        self.log = log
        self.limiter = RateLimiter(model_cfg["max_rpm"], sleep=sleep) if model_cfg.get("max_rpm") else None

    def _post(self, body):
        if self.limiter:
            self.limiter.wait()
        return self.post(body)

    def chat(self, messages, cache_index=None):
        """Send one chat request. cache_index marks the last shared message for prompt caching."""
        if cache_index is not None:
            messages = mark_cache(messages, cache_index, self.shared["cache_control"])
        body = request_body(self.model_cfg, self.shared, messages)
        start = time.monotonic()
        res, attempt, retry_log = with_retries(lambda: parse_completion(self._post(body), self.model_cfg, body),
                                               self.shared, self.log, self.model_key, self.sleep)
        res.update({"latency_s": round(time.monotonic() - start, 3), "retries": attempt, "retry_log": retry_log})
        return res


class BatchClient:
    """OpenRouter Batch API. One batch per protocol step; provider pinned with provider.only."""

    def __init__(self, model_key, model_cfg, shared, api_key, base_url, http=None, sleep=time.sleep, log=print):
        self.model_key = model_key
        self.model_cfg = model_cfg
        self.shared = shared
        self.api_key = api_key
        self.base = base_url.rstrip("/") + "/batches"
        self.http = http or (lambda method, url, body=None: http_json(method, url, self.api_key, body,
                                                                       self.shared["timeout_s"]))
        self.sleep = sleep
        self.log = log

    def body_for(self, messages, cache_index=None):
        if cache_index is not None:
            messages = mark_cache(messages, cache_index, self.shared["cache_control"])
        return request_body(self.model_cfg, self.shared, messages, batch=True)

    def submit(self, items):
        """items: list of (custom_id, body). Returns the batch id. `requests` must be serialized last."""
        payload = {
            "endpoint": "/v1/chat/completions",
            "model": self.model_cfg["batch_model_id"],
            "provider": {"only": [self.model_cfg["provider"]], "allow_fallbacks": False},
            "completion_window": "24h",
            "requests": [{"custom_id": cid, "body": body} for cid, body in items],
        }
        data, _, _ = with_retries(lambda: self.http("POST", self.base, payload), self.shared, self.log,
                                  f"{self.model_key} batch submit", self.sleep)
        return data["id"]

    def status(self, batch_id):
        data, _, _ = with_retries(lambda: self.http("GET", f"{self.base}/{batch_id}"), self.shared, self.log,
                                  f"{self.model_key} batch poll", self.sleep)
        return data

    def check_batch(self, data):
        """The batch job names the dated snapshot; it must be the pinned one (model_returned_ok)."""
        model, provider = data.get("model"), data.get("provider")
        if model not in self.model_cfg.get("model_returned_ok", []):
            raise ModelMismatch(f"batch {data.get('id')} ran {model!r}, expected {self.model_cfg.get('model_returned_ok')}")
        if provider is not None and provider != self.model_cfg["provider_name"]:
            raise ModelMismatch(f"batch {data.get('id')} provider {provider!r} != {self.model_cfg['provider_name']!r}")

    def parse_item(self, item, body):
        """One batch result -> (result dict, None) or (None, error string)."""
        if item.get("error"):
            return None, json.dumps(item["error"])[:300]
        resp = item.get("response") or {}
        if "body" in resp and "choices" not in resp:  # {status_code, body} envelope
            if resp.get("status_code", 200) >= 400:
                return None, f"HTTP {resp.get('status_code')}: {json.dumps(resp.get('body'))[:300]}"
            resp = resp["body"]
        try:
            res = parse_completion(resp, self.model_cfg, body)
        except ValueError as e:
            return None, str(e)
        res["model_requested"] = self.model_cfg["batch_model_id"]
        if res["cost_usd"] is None:  # batch results carry tokens but no cost: price them at the batch rate
            res["cost_usd"] = ((res["input_tokens"] or 0) * self.model_cfg["batch_price_in_per_mtok"]
                               + (res["output_tokens"] or 0) * self.model_cfg["batch_price_out_per_mtok"]) / 1e6
            res["cost_source"] = "tokens x batch price"
        return res, None


class FakeClient:
    """Same interface as OpenRouterClient, no network. Used by --dry-run and the tests.

    Responses are sized to the prompts' word limits; probes answer `probe_answer` (default "no",
    the worst case of three full rounds). Token counts are estimated at ~4 chars per token.
    """

    AGGREGATE = ", ".join(
        f"{k}: [placeholder setting for the cabin] Rationale: {'word ' * 25}".strip()
        for k in ("Ambient lighting", "Display", "Voice assistant", "Music", "Podcast/Audio", "Volume",
                  "Climate/Air Quality", "Windows", "Car controls (seat, mirrors, shades)")
    )

    def __init__(self, model_key, model_cfg, shared, probe_answer="no", batch=False):
        self.model_key = model_key
        self.model_cfg = model_cfg
        self.shared = shared
        self.probe_answer = probe_answer
        self.batch = batch
        self.bodies = []

    @staticmethod
    def _text_of(message):
        c = message["content"]
        return c if isinstance(c, str) else c[-1]["text"]

    def respond(self, messages):
        last, first = self._text_of(messages[-1]), self._text_of(messages[0])
        if "yes or no" in last:
            return self.probe_answer
        if "STEP 1: DRAFTS" in first:  # C0s: four drafts, then the final setting
            drafts = "\n\n".join(f"Person {k} draft: " + " ".join(["draft"] * 70) for k in range(1, 5))
            return drafts + "\n\nFINAL SETTING\n{" + self.AGGREGATE + "}"
        if "Consensus Aggregator" in first or "for four occupants" in first:
            return "{" + self.AGGREGATE + "}"
        if "Explain your preferred" in last:
            return " ".join(["draft"] * 70)
        return " ".join(["turn"] * 60)

    def chat(self, messages, cache_index=None):
        if cache_index is not None:
            messages = mark_cache(messages, cache_index, self.shared["cache_control"])
        body = request_body(self.model_cfg, self.shared, messages, batch=self.batch)
        self.bodies.append(body)
        text = self.respond(messages)
        tin, tout = len(json.dumps(messages)) // 4, len(text) // 4
        price = self.model_cfg["price_in_per_mtok"], self.model_cfg["price_out_per_mtok"]
        discount = 0.5 if self.batch else 1.0
        return {
            "text": text, "reasoning_text": None, "finish_reason": "stop",
            "model_returned": self.model_cfg["model_id"], "provider_returned": "fake",
            "usage": {}, "input_tokens": tin, "output_tokens": tout, "reasoning_tokens": 0,
            "cost_usd": discount * (tin / 1e6 * price[0] + tout / 1e6 * price[1]),
            "latency_s": 0.0, "retries": 0, "retry_log": [], "params_sent": params_sent(body), "request_body": body,
        }
