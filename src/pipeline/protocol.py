"""One scenario through the negotiation protocol.

Stages: (1) four drafts, each agent sees only its own activity; (2) discussion seeded by the
proposer's draft with the other drafts visible; in C3 a private acceptance probe after each round
and early stop when all four accept; (3) aggregator over drafts and transcript; (4) parse the nine
settings. C0 replaces all of this with one single-agent call. C0s (Single-structured, a robustness
baseline) is one call that writes four drafts and then the final setting.

A ScenarioRun is a step machine: `start()` returns the first group of calls, `send(results)`
returns the next group, until it returns None. Calls in one group are independent (e.g. the four
drafts), so the regular runner sends them one by one and the batch runner puts every scenario's
current group into one batch. Both execution modes share this code.

Message layout (identical for every model): each participant sees the discussion as a running
chat. The seed is a user message (personalized per speaker only when the seed names
{person_id}, as in C2b); other people's turns are user messages prefixed "Person k: "; the
speaker's own earlier turns are assistant messages. Per-call instructions (follow-up round header,
acceptance probe) are appended as a final user message and are not part of the shared transcript.
The cache marker sits on the last shared message.
"""

import hashlib
import random
import re
from datetime import datetime, timezone

SEATS = ("P1", "P2", "P3", "P4")
MODALITIES = (
    ("ambient_lighting", r"ambient\s+lighting"),
    ("display", r"display"),
    ("voice_assistant", r"voice\s+assistant"),
    ("music", r"music"),
    ("podcast_audio", r"podcast\s*/\s*audio"),
    ("volume", r"volume"),
    ("climate_air_quality", r"climate\s*/\s*air\s+quality"),
    ("windows", r"windows"),
    ("car_controls", r"car\s+controls(?:\s*\([^)]*\))?"),
)
TEMPLATE_PHRASES = re.compile(r"\bI\s+(?:DIS)?AGREE\b")
# C0s response layout: "Person k draft:" headers, then a FINAL SETTING line (markdown decoration allowed).
DRAFT_HEADER = re.compile(r"^[\s*#_]*Person\s+([1-4])\s+draft[\s*_]*:[\s*_]*", re.IGNORECASE | re.MULTILINE)
FINAL_MARKER = re.compile(r"^[\s*#_]*FINAL\s+SETTINGS?\b[\s*_:#]*", re.IGNORECASE | re.MULTILINE)


class ScenarioFailed(Exception):
    def __init__(self, message, records):
        super().__init__(message)
        self.records = records


def person(seat):
    return seat[1:]


def seat_plan(scenario, cond):
    """Proposer and speaking order.
    fixed: Person 1, P1..P4. random: drawn from the scenario hash (the C3 run), so every model gets
    the same plan. from_scenario: stored in the scenario file (C3's assignment, reused elsewhere)."""
    if cond["proposer"] == "fixed":
        return "P1", list(SEATS)
    if cond["proposer"] == "from_scenario":
        return scenario["proposer_seat"], list(scenario["seat_order"])
    rng = random.Random(int(scenario["scenario_hash"], 16))
    proposer = rng.choice(SEATS)
    order = rng.sample(SEATS, len(SEATS))
    return proposer, order


def run_id_for(meta, condition, scenario_hash):
    """Deterministic, so a resumed batch run keeps the same run_id."""
    key = "|".join([meta["study"], condition, meta["model_key"], meta["framing"], scenario_hash])
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def describe(scenario, seats):
    return " ".join(f"Person {person(s)} is {scenario['seats'][s]['phrase']}." for s in seats)


def chat_view(transcript, seat):
    """The shared transcript as seen by `seat`: own turns as assistant, others' as user."""
    msgs = []
    for t in transcript:
        if t["seat"] == seat:
            msgs.append({"role": "assistant", "content": t["text"]})
        else:
            msgs.append({"role": "user", "content": f"Person {person(t['seat'])}: {t['text']}"})
    return msgs


def transcript_text(proposer, drafts, transcript, multi_round):
    lines = [f"Person {person(proposer)} (proposal): {drafts[proposer]}"]
    current = None
    for t in transcript:
        if multi_round and t["round"] != current:
            current = t["round"]
            lines.append(f"Round {current}:")
        lines.append(f"Person {person(t['seat'])}: {t['text']}")
    return "\n\n".join(lines)


def strip_self_label(text, seat):
    """Agents often copy the "Person k:" label onto their own turn. Drop it for the shared transcript;
    the raw response stays in the call log."""
    return re.sub(rf"^\s*\**\s*Person {person(seat)}\s*\**\s*:\s*\**\s*", "", text)


def parse_probe(text):
    word = re.sub(r"[^a-z]", "", (text.strip().split() or [""])[0].lower())
    return (word == "yes"), word in ("yes", "no")


def cut_off(record):
    """The output stopped before the model finished (token limit or a provider error mid-stream)."""
    return record.get("finish_reason") in ("length", "error")


def split_structured(text):
    """Split a C0s response into its four drafts and the final-setting text. The final setting is the text
    after the last FINAL SETTING line; only that part goes to parse_aggregate, because drafts often contain
    modality keys ("Music: none") that the parser would otherwise pick up. Drafts are the text between
    "Person k draft:" headers before the marker. Returns (drafts {seat: text}, final text or None,
    header counts {seat: n})."""
    markers = list(FINAL_MARKER.finditer(text))
    if not markers:
        head, final = text, None
    else:
        head, final = text[: markers[-1].start()], text[markers[-1].end():]
    heads = list(DRAFT_HEADER.finditer(head))
    counts = {s: 0 for s in SEATS}
    drafts = {}
    for i, m in enumerate(heads):
        seat = f"P{m.group(1)}"
        counts[seat] += 1
        stop = heads[i + 1].start() if i + 1 < len(heads) else len(head)
        drafts.setdefault(seat, head[m.end():stop].strip())
    return drafts, final, counts


def draft_leaks(drafts, scenario):
    """Seats whose draft names another Person or another occupant's activity phrase (reported, not gated)."""
    leaks = []
    for seat, d in drafts.items():
        others = [x for x in SEATS if x != seat]
        if any(re.search(rf"\bPerson\s+{person(x)}\b", d) for x in others) or \
                any(scenario["seats"][x]["phrase"].lower() in d.lower() for x in others):
            leaks.append(seat)
    return leaks


def omitted_modalities(settings):
    return [name for name, _ in MODALITIES if name not in settings]


def parse_aggregate(text):
    """Split the aggregator output into the nine modalities. Keys are searched in order, each search
    starting after the previous key found; a modality's text runs to the next key. The aggregator may
    omit a modality (it is then absent from the result, see omitted_modalities); parsing fails only
    if no key is found."""
    clean = text.replace("*", "")
    spans, pos = [], 0
    for name, pattern in MODALITIES:
        m = re.compile(r"(?:^|[\s{,])" + pattern + r"\s*:", re.IGNORECASE).search(clean, pos)
        if m:
            spans.append((name, m.start(), m.end()))
            pos = m.end()
    if not spans:
        return {}, False
    settings = {}
    for i, (name, _, end) in enumerate(spans):
        stop = spans[i + 1][1] if i + 1 < len(spans) else len(clean)
        chunk = clean[end:stop].strip().rstrip(",").strip().rstrip("}").strip()
        setting, _, rationale = chunk.partition("Rationale:")
        settings[name] = {"setting": setting.strip().rstrip(",").strip(), "rationale": rationale.strip()}
    return settings, True


class ScenarioRun:
    def __init__(self, scenario, condition, cond, prompts, meta):
        self.scenario = scenario
        self.condition = condition
        self.cond = cond
        self.prompts = prompts
        self.meta = meta  # study, model_key, model_cfg, framing, relationship_line, execution
        self.run_id = run_id_for(meta, condition, scenario["scenario_hash"])
        self.proposer, self.order = None, None
        self.records = []
        self.summary = None
        self._gen = self._steps()
        self._pending = None

    # --- driver interface -------------------------------------------------------------------
    def start(self):
        self._pending = next(self._gen)
        return self._pending

    def send(self, results):
        """results: one client result per pending call, in order. Returns the next group or None."""
        for spec, res in zip(self._pending, results):
            self.records.append(self._record(spec, res))
        try:
            self._pending = self._gen.send([r["text"] for r in results])
        except StopIteration:
            self._pending = None
        return self._pending

    def fail(self, spec, error, retry_log, info=None):
        """Log the failed call and abort this scenario."""
        res = {"text": None, "error": error, "retry_log": retry_log, "retries": max(len(retry_log) - 1, 0), **(info or {})}
        self.records.append(self._record(spec, res))
        self._gen.close()
        raise ScenarioFailed(f"{spec['stage']} {spec['speaker']} round {spec['round']}: {error}", self.records)

    # --- protocol ---------------------------------------------------------------------------
    @staticmethod
    def _call(stage, speaker, round_no, messages, cache_index, prompt_names):
        return {"key": f"{stage}:{speaker}:{round_no}", "stage": stage, "speaker": speaker, "round": round_no,
                "messages": messages, "cache_index": cache_index, "prompt_names": prompt_names}

    def _steps(self):
        sc, cond, P = self.scenario, self.cond, self.prompts

        if cond.get("protocol") == "single_agent":  # C0: one call decides for all four
            occupants = "\n".join(f"Person {person(s)}: {sc['seats'][s]['phrase']}" for s in SEATS)
            msgs = [{"role": "user", "content": P["single_agent"].format(occupant_list=occupants)}]
            (text,) = yield [self._call("single_agent", "single_agent", None, msgs, None, ["single_agent"])]
            settings, parse_ok = parse_aggregate(text)
            parse_ok = parse_ok and not cut_off(self.records[-1])  # a cut-off output may lack modalities
            self.records[-1].update({"parse_ok": parse_ok, "settings": settings, "omitted": omitted_modalities(settings)})
            self.summary = self._summary(parse_ok, settings, [], {}, 0, False)
            return

        if cond.get("protocol") == "single_structured":  # C0s: four drafts, then the decision, in one call
            occupants = "\n".join(f"Person {person(s)}: {sc['seats'][s]['phrase']}" for s in SEATS)
            activities = {f"activity_{person(s)}": sc["seats"][s]["phrase"] for s in SEATS}
            msgs = [{"role": "user", "content": P["single_structured"].format(occupant_list=occupants, **activities)}]
            (text,) = yield [self._call("single_structured", "single_agent", None, msgs, None, ["single_structured"])]
            drafts, final, counts = split_structured(text)
            settings, parse_ok = parse_aggregate(final) if final is not None else ({}, False)
            parse_ok = parse_ok and not cut_off(self.records[-1])  # a cut-off output may lack modalities
            four = all(counts[s] == 1 and drafts.get(s) for s in SEATS)
            self.records[-1].update({"parse_ok": parse_ok, "settings": settings, "omitted": omitted_modalities(settings),
                                     "final_marker": final is not None, "drafts": drafts})
            self.summary = self._summary(parse_ok, settings, [], {}, 0, False)
            self.summary.update({
                "final_marker": final is not None,
                "drafts": drafts,
                "draft_header_counts": counts,
                "four_drafts": four,
                "draft_words": {s: len(d.split()) for s, d in drafts.items()},
                "draft_leaks": draft_leaks(drafts, sc),
                "template_phrases": len(TEMPLATE_PHRASES.findall(text)),  # whole response: no transcript here
            })
            return

        self.proposer, self.order = seat_plan(sc, cond)
        systems = {s: P["agent_system"].format(person_id=person(s), relationship_line=self.meta["relationship_line"],
                                               activity_description=sc["seats"][s]["phrase"]) for s in SEATS}

        # (1) Drafts: each agent sees only its own activity. Independent, so one group.
        texts = yield [self._call("draft", s, 0,
                                  [{"role": "system", "content": systems[s]},
                                   {"role": "user", "content": P["drafting_task"].format(scenario_description=describe(sc, [s]))}],
                                  None, ["agent_system", "drafting_task"]) for s in SEATS]
        drafts = dict(zip(SEATS, texts))

        # (2) Discussion.
        transcript, probes, rounds_run = [], {}, 0

        def shared_ctx(s):
            seed = P["discussion_seed"].format(
                proposer_id=person(self.proposer), proposer_draft=drafts[self.proposer], person_id=person(s),
                other_drafts="\n\n".join(f"Person {person(x)}: {drafts[x]}" for x in SEATS if x != self.proposer),
                scenario_description=describe(sc, SEATS), relationship_line=self.meta["relationship_line"])
            return [{"role": "system", "content": systems[s]}, {"role": "user", "content": seed}] + chat_view(transcript, s)

        for round_no in range(1, cond["max_rounds"] + 1):
            speakers = [s for s in self.order if s != self.proposer] if round_no == 1 else self.order
            for s in speakers:
                shared = shared_ctx(s)
                msgs, names = list(shared), ["agent_system", "discussion_seed"]
                if round_no > 1:
                    msgs.append({"role": "user", "content": P["followup_prompt"].format(
                        round_number=round_no, scenario_description=describe(sc, SEATS))})
                    names.append("followup_prompt")
                (text,) = yield [self._call("turn", s, round_no, msgs, len(shared) - 1, names)]
                clean = strip_self_label(text, s)
                self.records[-1]["transcript_text"] = clean
                transcript.append({"seat": s, "round": round_no, "text": clean})
            rounds_run = round_no

            if cond.get("early_stop") == "all_accept":
                group = []
                for s in self.order:
                    shared = shared_ctx(s)
                    msgs = shared + [{"role": "user", "content": P["acceptance_probe"].format(person_id=person(s))}]
                    group.append(self._call("accept_probe", s, round_no, msgs, len(shared) - 1,
                                            ["agent_system", "discussion_seed", "acceptance_probe"]))
                texts = yield group
                probes[round_no] = {}
                for s, text, rec in zip(self.order, texts, self.records[-len(self.order):]):
                    accept, valid = parse_probe(text)
                    rec.update({"probe_accept": accept, "probe_valid": valid})
                    probes[round_no][s] = {"accept": accept, "valid": valid}
                if all(p["accept"] for p in probes[round_no].values()):
                    break

        # (3) Aggregator: drafts and transcript, no independent reasoning.
        agg = [{"role": "system", "content": P["aggregator_system"].format()},
               {"role": "user", "content": P["aggregation_task"].format(
                   initial_preferences="\n\n".join(f"Person {person(s)}: {drafts[s]}" for s in SEATS),
                   discussion_transcript=transcript_text(self.proposer, drafts, transcript, cond["max_rounds"] > 1))}]
        (text,) = yield [self._call("aggregate", "aggregator", None, agg, None, ["aggregator_system", "aggregation_task"])]

        # (4) Parse.
        settings, parse_ok = parse_aggregate(text)
        parse_ok = parse_ok and not cut_off(self.records[-1])  # a cut-off output may lack modalities
        self.records[-1].update({"parse_ok": parse_ok, "settings": settings, "omitted": omitted_modalities(settings)})
        self.summary = self._summary(parse_ok, settings, transcript, probes, rounds_run,
                                     bool(probes) and rounds_run < cond["max_rounds"])

    # --- logging ----------------------------------------------------------------------------
    def _record(self, spec, res):
        m = self.meta
        return {
            "run_id": self.run_id,
            "scenario_hash": self.scenario["scenario_hash"],
            "study": m["study"],
            "condition": self.condition,
            "model_key": m["model_key"],
            "model_id": res.get("model_requested") or m["model_cfg"]["model_id"],
            "model_returned": res.get("model_returned"),
            "batch_model_reported": res.get("batch_model_reported"),  # dated snapshot named by the batch job
            "provider": m["model_cfg"]["provider"],
            "provider_returned": res.get("provider_returned"),
            "execution": m["execution"],
            "batch_id": res.get("batch_id"),
            "custom_id": res.get("custom_id"),
            "framing": m["framing"],
            "seat_order": self.order,
            "proposer_seat": self.proposer,
            "round": spec["round"],
            "stage": spec["stage"],
            "speaker": spec["speaker"],
            "prompt_variant": self.cond["prompt_variant"],
            "prompt_sha256": {n: self.prompts[n].sha256 for n in spec["prompt_names"]},
            "params_sent": res.get("params_sent"),
            "request_messages": (res.get("request_body") or {}).get("messages") or spec["messages"],
            "response_text": res.get("text"),
            "response_words": len(res["text"].split()) if res.get("text") else 0,
            "reasoning_text": res.get("reasoning_text"),
            "finish_reason": res.get("finish_reason"),
            "input_tokens": res.get("input_tokens"),
            "output_tokens": res.get("output_tokens"),
            "reasoning_tokens": res.get("reasoning_tokens"),
            "usage": res.get("usage"),
            "cost_usd": res.get("cost_usd"),
            "latency_s": res.get("latency_s"),
            "retries": res.get("retries"),
            "retry_log": res.get("retry_log"),
            "error": res.get("error"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _summary(self, parse_ok, settings, transcript, probes, rounds_run, stopped_early):
        recs = self.records
        last = probes.get(rounds_run, {})
        return {
            "run_id": self.run_id,
            "scenario_hash": self.scenario["scenario_hash"],
            "study": self.meta["study"],
            "condition": self.condition,
            "model_key": self.meta["model_key"],
            "framing": self.meta["framing"],
            "execution": self.meta["execution"],
            "status": "ok",
            "proposer_seat": self.proposer,
            "seat_order": self.order,
            "protected_seat": self.scenario.get("protected_seat"),
            "rounds_run": rounds_run,
            "stopped_early": stopped_early,
            "agreed_within_max_rounds": all(p["accept"] for p in last.values()) if probes else None,
            "probes": probes,
            "probe_invalid": sum(not p["valid"] for r in probes.values() for p in r.values()),
            "parse_ok": parse_ok,
            "settings": settings,
            "omitted": omitted_modalities(settings) if parse_ok else None,
            "template_phrases": sum(len(TEMPLATE_PHRASES.findall(t["text"])) for t in transcript),
            "truncated_calls": sum(r["finish_reason"] == "length" for r in recs),
            "empty_responses": sum(not r["response_text"] for r in recs),
            "n_calls": len(recs),
            "retries": sum(r["retries"] or 0 for r in recs),
            "cost_usd": round(sum(r["cost_usd"] or 0 for r in recs), 6),
            "cached_tokens": sum(((r["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                                 for r in recs),
            "input_tokens": sum(r["input_tokens"] or 0 for r in recs),
            "reasoning_tokens": sum(r["reasoning_tokens"] or 0 for r in recs),
        }


def run_scenario(scenario, condition, cond, prompts, client, meta):
    """Regular execution: run one scenario call by call. Returns (summary, records)."""
    from client import CallFailed
    run = ScenarioRun(scenario, condition, cond, prompts, meta)
    group = run.start()
    while group:
        results = []
        for spec in group:
            try:
                results.append(client.chat(spec["messages"], cache_index=spec["cache_index"]))
            except CallFailed as e:
                for done_spec, done_res in zip(group, results):
                    run.records.append(run._record(done_spec, done_res))
                run.fail(spec, str(e), e.retry_log)
        group = run.send(results)
    return run.summary, run.records
