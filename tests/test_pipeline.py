"""Offline checks for the simulation pipeline (fake clients, no API calls).

Run: python -m unittest discover tests
"""

import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/pipeline"))

import batch_runner as br  # noqa: E402
import client as cl  # noqa: E402
import config as cf  # noqa: E402
import protocol as pr  # noqa: E402

MODELS = cf.load_toml(cf.MODELS_PATH)
_ALL = cf.load_toml(cf.CONDITIONS_PATH)
CONDS = {**_ALL["study1"]["conditions"], **_ALL["study2"]["conditions"], **_ALL["robustness"]["conditions"]}
SHARED = MODELS["shared_params"]
COMMON = cf.load_scenarios("scenarios/common_300.jsonl")
C3_SCENARIOS = cf.load_scenarios("scenarios/study1_scenarios.jsonl", subsample_only=True)
REQUIRED = ["run_id", "scenario_hash", "study", "condition", "model_id", "model_returned", "provider", "execution",
            "batch_id", "framing", "seat_order", "proposer_seat", "round", "stage", "speaker", "prompt_variant",
            "params_sent", "request_messages", "response_text", "reasoning_text", "input_tokens", "output_tokens",
            "reasoning_tokens", "cost_usd", "latency_s", "retries", "timestamp"]


def meta(model="sonnet", execution="regular", framing="none"):
    return {"study": "test", "model_key": model, "model_cfg": MODELS["agents"][model], "shared": SHARED,
            "framing": framing, "relationship_line": cf.relationship_line(framing), "execution": execution}


def text_of(message):
    c = message["content"]
    return c if isinstance(c, str) else c[-1]["text"]


def run(condition, probe_answer="no", model="sonnet", scenario=None, framing="none"):
    fake = cl.FakeClient(model, MODELS["agents"][model], SHARED, probe_answer=probe_answer)
    cond = CONDS[condition]
    sc = scenario or (C3_SCENARIOS[0] if condition == "C3" else COMMON[0])
    summary, records = pr.run_scenario(sc, condition, cond, cf.load_prompts(cond), fake, meta(model, framing=framing))
    return summary, records, fake


class Protocol(unittest.TestCase):
    def test_one_round_conditions_use_the_c3_plan(self):
        sc = COMMON[0]
        for c in ("C1", "C2", "C2b"):
            summary, records, _ = run(c, scenario=sc)
            self.assertEqual([r["stage"] for r in records], ["draft"] * 4 + ["turn"] * 3 + ["aggregate"])
            expected = [s for s in sc["seat_order"] if s != sc["proposer_seat"]]
            self.assertEqual([r["speaker"] for r in records if r["stage"] == "turn"], expected)
            self.assertEqual(summary["proposer_seat"], sc["proposer_seat"])
            self.assertTrue(summary["parse_ok"])

    def test_c2b_seed_is_personalized_and_others_are_not(self):
        sc = COMMON[0]
        _, b, _ = run("C2b", scenario=sc)
        _, n, _ = run("C2", scenario=sc)
        for r in (x for x in b if x["stage"] == "turn"):
            self.assertIn(f"You represent Person {r['speaker'][1:]}.", text_of(r["request_messages"][1]))
        for r in n:
            self.assertNotIn("You represent", json.dumps(r["request_messages"]))
        seeds = {text_of(r["request_messages"][1]) for r in n if r["stage"] == "turn"}
        self.assertEqual(len(seeds), 1)  # C2: one broadcast seed

    def test_c3_worst_case_and_early_stop(self):
        summary, records, _ = run("C3", "no")
        self.assertEqual((summary["n_calls"], summary["rounds_run"], summary["stopped_early"]), (28, 3, False))
        self.assertEqual({r["stage"] for r in records}, {"draft", "turn", "accept_probe", "aggregate"})
        summary, _, _ = run("C3", "Yes.")
        self.assertEqual((summary["n_calls"], summary["rounds_run"], summary["stopped_early"]), (12, 1, True))

    def test_c3_plan_matches_the_stored_assignment(self):
        # the hash-seeded C3 plan must equal what common_300 stored from the C3 logs
        by_hash = {s["scenario_hash"]: s for s in COMMON}
        for sc in C3_SCENARIOS:
            stored = by_hash[sc["scenario_hash"]]
            self.assertEqual(pr.seat_plan(sc, CONDS["C3"]), (stored["proposer_seat"], stored["seat_order"]))

    def test_c0_single_call(self):
        summary, records, _ = run("C0")
        self.assertEqual([r["stage"] for r in records], ["single_agent"])
        self.assertIn("Person 1:", text_of(records[0]["request_messages"][0]))
        self.assertTrue(summary["parse_ok"])

    def test_c0s_single_call_with_drafts(self):
        summary, records, _ = run("C0s")
        self.assertEqual([r["stage"] for r in records], ["single_structured"])
        prompt = text_of(records[0]["request_messages"][0])
        for s in pr.SEATS:
            phrase = COMMON[0]["seats"][s]["phrase"]
            self.assertIn(f"Current situation: Person {pr.person(s)} is {phrase}.", prompt)
        self.assertNotRegex(prompt.lower(), r"consensus|agree|work together")
        self.assertTrue(summary["parse_ok"] and summary["four_drafts"] and summary["final_marker"])
        self.assertEqual(len(summary["settings"]), 9)

    def test_c0s_split_ignores_keys_inside_drafts(self):
        text = ("**Person 1 draft:** Music: jazz, because I relax.\n\nPerson 2 draft: Display: off for Person 1.\n\n"
                "Person 3 draft: Windows: down.\n\nPerson 4 draft: Volume: low.\n\n**FINAL SETTING**\n"
                "{Ambient lighting: Dim Rationale: a, Display: Off Rationale: b, Voice assistant: None Rationale: c, "
                "Music: None Rationale: d, Podcast/Audio: None Rationale: e, Volume: Low Rationale: f, "
                "Climate/Air Quality: AC Rationale: g, Windows: Up Rationale: h, "
                "Car controls (seat, mirrors, shades): Recline Rationale: i}")
        drafts, final, counts = pr.split_structured(text)
        self.assertEqual(drafts["P1"], "Music: jazz, because I relax.")
        self.assertEqual(counts, {s: 1 for s in pr.SEATS})
        settings, ok = pr.parse_aggregate(final)
        self.assertEqual(settings["music"]["setting"], "None")
        self.assertEqual(settings["windows"]["setting"], "Up")
        self.assertEqual(pr.draft_leaks(drafts, COMMON[0]), ["P2"])
        self.assertIsNone(pr.split_structured("Person 1 draft: x")[1])  # no marker: nothing to parse

    def test_study2_framing_reaches_agents_not_aggregator(self):
        for framing in ("carpool", "family"):
            _, records, _ = run("S2", framing=framing)
            line = cf.relationship_line(framing).strip()
            for r in records:
                msgs = r["request_messages"]
                agent = r["stage"] != "aggregate"
                self.assertEqual(line in json.dumps(msgs), agent)
                self.assertEqual(line in text_of(msgs[0]), agent)
                if r["stage"] == "turn":  # also in the "Current situation" block of the seed
                    seed = text_of(msgs[1])
                    self.assertIn(f"Current situation: {pr.describe(COMMON[0], pr.SEATS)}\n{line}", seed)
                self.assertNotIn("considered equal occupants", json.dumps(msgs))
                self.assertEqual("no occupant has a" in json.dumps(msgs), agent)

    def test_study1_prompts_unchanged_by_study2(self):
        _, records, _ = run("C2")
        system = text_of(records[0]["request_messages"][0])
        self.assertIn("all passengers\nare considered equal occupants.\nPerson 1's situation", system)
        self.assertNotIn("occupants are", text_of(next(r for r in records if r["stage"] == "turn")["request_messages"][1]))

    def test_message_layout_and_cache_marker(self):
        _, records, _ = run("C3", "no")
        last = [r for r in records if r["stage"] == "turn"][-1]
        msgs = last["request_messages"]
        self.assertEqual((msgs[0]["role"], msgs[1]["role"], msgs[-1]["role"]), ("system", "user", "user"))
        own_turns = 1 if last["speaker"] == last["proposer_seat"] else 2
        self.assertEqual([m["role"] for m in msgs[2:-1]].count("assistant"), own_turns)
        self.assertEqual([i for i, m in enumerate(msgs) if isinstance(m["content"], list)], [len(msgs) - 2])

    def test_request_bodies_differ_only_where_allowed(self):
        bodies = {m: run("C2", model=m)[2].bodies[5] for m in ("sonnet", "luna", "deepseek")}
        strip = lambda b: {k: v for k, v in b.items() if k not in ("model", "provider", "reasoning")}
        self.assertEqual(strip(bodies["sonnet"]), strip(bodies["luna"]))
        self.assertEqual(strip(bodies["sonnet"]), strip(bodies["deepseek"]))
        self.assertEqual(bodies["sonnet"]["reasoning"], {"effort": "minimal"})
        self.assertEqual(bodies["luna"]["reasoning"], {"effort": "none"})
        self.assertEqual(bodies["deepseek"]["reasoning"], {"enabled": False})
        self.assertNotIn("temperature", bodies["deepseek"])

    def test_required_log_fields(self):
        _, records, _ = run("C3", "no")
        for r in records:
            for k in REQUIRED:
                self.assertIn(k, r)


class RateLimit(unittest.TestCase):
    def test_limiter_spaces_requests(self):
        now, slept = [0.0], []
        lim = cl.RateLimiter(20, clock=lambda: now[0], sleep=lambda s: slept.append(s))
        for _ in range(3):
            lim.wait()
        self.assertEqual(slept, [3.0, 6.0])  # 60/20 = 3 s apart


class Parsing(unittest.TestCase):
    def test_aggregate(self):
        text = ("{Ambient lighting: Dim Rationale: P1 sleeps, Display: Off Rationale: glare, Voice assistant: Quiet "
                "Rationale: q, Music: None Rationale: s, Podcast/Audio: None Rationale: s, Volume: Low Rationale: q, "
                "Climate/Air Quality: AC Rationale: c, Windows: Up Rationale: n, Car controls (seat, mirrors, shades): "
                "Recline Rationale: rest}")
        settings, ok = pr.parse_aggregate(text)
        self.assertTrue(ok)
        self.assertEqual(settings["display"], {"setting": "Off", "rationale": "glare"})
        self.assertEqual(pr.parse_aggregate("no modality keys here"), ({}, False))

    def test_aggregate_may_omit_a_modality(self):
        text = ("{Ambient lighting: Dim Rationale: a, Display: Off Rationale: b, Voice assistant: Quiet Rationale: c, "
                "Music: None Rationale: d, Podcast/Audio: None Rationale: e, Volume: Low Rationale: f, "
                "Climate/Air Quality: AC Rationale: g, Car controls (seat, mirrors, shades): All windows up. "
                "Recline Rationale: h}")
        settings, ok = pr.parse_aggregate(text)
        self.assertTrue(ok)
        self.assertEqual(pr.omitted_modalities(settings), ["windows"])
        self.assertEqual(settings["climate_air_quality"], {"setting": "AC", "rationale": "g"})
        self.assertEqual(settings["car_controls"]["setting"], "All windows up. Recline")

    def test_probe_and_self_label(self):
        self.assertEqual(pr.parse_probe("Yes."), (True, True))
        self.assertEqual(pr.parse_probe("Probably yes"), (False, False))
        self.assertEqual(pr.strip_self_label("**Person 3:** ok", "P3"), "ok")
        self.assertEqual(pr.strip_self_label("Person 2, fine.", "P1"), "Person 2, fine.")


def completion(model_cfg, text="hi", provider=None, model=None):  # noqa: D401
    return {"model": model or model_cfg["model_id"], "provider": provider or model_cfg["provider_name"],
            "choices": [{"message": {"content": text, "reasoning": None}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0,
                      "cost_details": {"upstream_inference_cost": 0.001}}}


class Client(unittest.TestCase):
    def make(self, responses, model="luna"):
        calls = []

        def post(body):
            calls.append(body)
            r = responses[len(calls) - 1]
            if isinstance(r, Exception):
                raise r
            return r

        c = cl.OpenRouterClient(model, MODELS["agents"][model], SHARED, "key", "https://x", post=post,
                                sleep=lambda s: None, log=lambda *a: None)
        return c, calls

    def test_retry_then_ok_and_byok_cost(self):
        err = urllib.error.HTTPError("u", 429, "rate", {"retry-after": "0"}, io.BytesIO(b"{}"))
        c, calls = self.make([err, completion(MODELS["agents"]["luna"])])
        res = c.chat([{"role": "user", "content": "x"}])
        self.assertEqual((res["text"], res["retries"], len(calls), res["cost_usd"]), ("hi", 1, 2, 0.001))
        self.assertEqual(res["params_sent"]["provider"], {"order": ["openai"], "allow_fallbacks": False})

    def test_400_fails_fast(self):
        c, calls = self.make([urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b"bad"))])
        with self.assertRaises(cl.CallFailed):
            c.chat([{"role": "user", "content": "x"}])
        self.assertEqual(len(calls), 1)

    def test_model_or_provider_mismatch_aborts(self):
        cfg = MODELS["agents"]["deepseek"]
        for bad in (completion(cfg, provider="Fireworks"), completion(cfg, model="deepseek/other")):
            c, calls = self.make([bad], model="deepseek")
            with self.assertRaises(cl.ModelMismatch):
                c.chat([{"role": "user", "content": "x"}])
            self.assertEqual(len(calls), 1)


class FakeBatchAPI:
    """Simulates OpenRouter /batches: completes on the first poll; can fail chosen custom_ids once."""

    def __init__(self, model_cfg, respond, fail_once=(), provider=None, batch_model=None):
        self.model_cfg, self.respond, self.fail_once, self.provider = model_cfg, respond, set(fail_once), provider
        self.batch_model = batch_model
        self.batches, self.submitted = {}, []

    def __call__(self, method, url, body=None):
        if method == "POST":
            bid = f"b{len(self.batches)}"
            self.submitted.append(body)
            results = []
            for r in body["requests"]:
                if r["custom_id"] in self.fail_once:
                    self.fail_once.discard(r["custom_id"])
                    results.append({"custom_id": r["custom_id"], "error": {"message": "overloaded"}})
                else:
                    resp = completion(self.model_cfg, self.respond(r["body"]["messages"]), provider=self.provider)
                    resp["usage"] = {"prompt_tokens": 100, "completion_tokens": 20}  # real batch items carry no cost
                    results.append({"custom_id": r["custom_id"], "response": resp})
            self.batches[bid] = {"id": bid, "status": "completed", "results": results,
                                 "model": self.batch_model or self.model_cfg["model_returned_ok"][0],
                                 "provider": self.model_cfg["provider_name"]}
            return {"id": bid, "status": "validating"}
        return self.batches[url.rsplit("/", 1)[1]]


class Batch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.cfg = MODELS["agents"]["deepseek"]
        self.respond = cl.FakeClient("deepseek", self.cfg, SHARED).respond

    def tearDown(self):
        self.tmp.cleanup()

    def drive(self, api, scenarios):
        client = cl.BatchClient("deepseek", self.cfg, SHARED, "key", "https://x", http=api,
                                sleep=lambda s: None, log=lambda *a: None)
        done = []
        runner = br.BatchRunner(client, self.folder, lambda recs, s: done.append((recs, s)),
                                log=lambda *a: None, poll_s=0, sleep=lambda s: None)
        cond = CONDS["C2"]
        runner.run([pr.ScenarioRun(sc, "C2", cond, cf.load_prompts(cond), meta("deepseek", "batch")) for sc in scenarios])
        return done

    def test_five_steps_lockstep_and_batch_payload(self):
        api = FakeBatchAPI(self.cfg, self.respond)
        done = self.drive(api, COMMON[:3])
        self.assertEqual([len(b["requests"]) for b in api.submitted], [12, 3, 3, 3, 3])  # drafts, 3 turns, aggregator
        first = api.submitted[0]
        self.assertEqual(list(first)[-1], "requests")  # requests serialized last
        self.assertEqual(first["model"], "deepseek/deepseek-v4.1-flash:batch")
        self.assertEqual(first["provider"], {"only": ["deepinfra/fp8"], "allow_fallbacks": False})
        self.assertNotIn("model", first["requests"][0]["body"])
        self.assertTrue(all(s["status"] == "ok" and s["parse_ok"] for _, s in done))
        self.assertTrue(all(r["batch_id"] and r["execution"] == "batch" for recs, _ in done for r in recs))
        r = done[0][0][0]
        expected = (r["input_tokens"] * self.cfg["batch_price_in_per_mtok"] + r["output_tokens"] * self.cfg["batch_price_out_per_mtok"]) / 1e6
        self.assertAlmostEqual(r["cost_usd"], expected)

    def test_chunks_are_submitted_before_any_is_collected(self):
        api = FakeBatchAPI(self.cfg, self.respond)
        calls = []

        def log(method, url, body=None):
            calls.append(method)
            return api(method, url, body)
        old = br.CHUNK
        br.CHUNK = 5
        try:
            self.drive(log, COMMON[:3])  # 12 drafts -> 3 chunks
        finally:
            br.CHUNK = old
        self.assertEqual(calls[:4], ["POST", "POST", "POST", "GET"])

    def test_failed_item_is_resubmitted_and_counted(self):
        cid = f"{COMMON[0]['scenario_hash']}-draft-P2-0"
        api = FakeBatchAPI(self.cfg, self.respond, fail_once=[cid])
        done = self.drive(api, COMMON[:1])
        self.assertEqual(len(api.submitted), 6)
        draft = [r for r in done[0][0] if r["stage"] == "draft" and r["speaker"] == "P2"][0]
        self.assertEqual(draft["retries"], 1)

    def test_resume_reuses_cached_results_without_resubmitting(self):
        self.drive(FakeBatchAPI(self.cfg, self.respond), COMMON[:2])
        api2 = FakeBatchAPI(self.cfg, self.respond)
        done = self.drive(api2, COMMON[:2])  # same folder: every result is cached
        self.assertEqual(api2.submitted, [])
        self.assertEqual(len(done), 2)

    def test_custom_ids_use_allowed_characters(self):
        api = FakeBatchAPI(self.cfg, self.respond)
        self.drive(api, COMMON[:1])
        import re
        for b in api.submitted:
            for r in b["requests"]:
                self.assertRegex(r["custom_id"], r"^[A-Za-z0-9_-]+$")

    def test_not_found_right_after_submit_is_retried(self):
        api = FakeBatchAPI(self.cfg, self.respond)
        misses = {"n": 2}

        def flaky(method, url, body=None):
            if method == "GET" and misses["n"] > 0:
                misses["n"] -= 1
                raise urllib.error.HTTPError(url, 404, "nf", {}, io.BytesIO(b"not found"))
            return api(method, url, body)
        done = self.drive(flaky, COMMON[:1])
        self.assertEqual(done[0][1]["status"], "ok")

    def test_wrong_batch_snapshot_aborts(self):
        with self.assertRaises(cl.ModelMismatch):
            self.drive(FakeBatchAPI(self.cfg, self.respond, batch_model="deepseek/deepseek-v4.1-flash-20261017"), COMMON[:1])

    def test_batch_alias_in_results_is_accepted(self):
        cfg = self.cfg
        api = FakeBatchAPI(cfg, self.respond)
        orig = api.__call__

        def alias(method, url, body=None):
            out = orig(method, url, body)
            if method == "GET":
                for r in out["results"]:
                    r["response"] = {"status_code": 200, "body": {**r["response"], "model": cfg["batch_model_id"]}}
            return out
        done = self.drive(alias, COMMON[:1])
        self.assertEqual(done[0][1]["status"], "ok")
        self.assertEqual(done[0][0][0]["batch_model_reported"], cfg["model_returned_ok"][0])

    def test_network_outage_while_polling_is_survived(self):
        api = FakeBatchAPI(self.cfg, self.respond)
        drops = {"n": 6}  # more than max_retries consecutive failures

        def flaky(method, url, body=None):
            if method == "GET" and drops["n"] > 0:
                drops["n"] -= 1
                raise urllib.error.URLError("nodename nor servname provided")
            return api(method, url, body)
        done = self.drive(flaky, COMMON[:1])
        self.assertEqual(done[0][1]["status"], "ok")

    def test_provider_mismatch_in_batch_aborts(self):
        with self.assertRaises(cl.ModelMismatch):
            self.drive(FakeBatchAPI(self.cfg, self.respond, provider="Sail Research"), COMMON[:1])


if __name__ == "__main__":
    unittest.main()
