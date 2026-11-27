"""Read judge outputs into analysis form. The raw responses in runs/judge/ are never changed; the rules
below are applied when reading, identically for every set (full run, sealed 150, retest, pilots).

Rules applied in code:
  detail_change     With no discussion so far (drafts, aggregator outputs, C0 outputs), detail_change is
                    always "no", whatever the judge returned.
  others_expanded   In per_seat, "others=<state>" expands to the seats not named elsewhere in the string.
  per_seat_dropped  per_seat is filled but state is a single value: keep the state, drop per_seat.
  group_missing     state is "per_seat" but per_seat is empty or unparseable: the group is coded as
                    missing for that text (state "missing", not "not_mentioned") and is excluded from
                    analyses that need that group.

Each parsed group carries: state, per_seat (normalized "P1=on; P3=off" string, "" unless state is
per_seat), per_seat_map ({seat: state}), detail_change."""
import json
import re

from judge_inputs import GROUPS, SEATS

NO_DISCUSSION = {"draft", "aggregator_output", "c0_output"}
MISSING = "missing"
RULES = ("detail_change_forced_no", "others_expanded", "per_seat_dropped", "group_missing")
_TOKEN = re.compile(r"^\s*(P[1-4]|others)\s*=\s*([a-z_]+)\s*$", re.IGNORECASE)


def parse_seats(text, allowed):
    """{seat: state} or None if empty or unparseable. Accepts ';' or ',' separators."""
    parts = [p for p in re.split(r"[;,]", text or "") if p.strip()]
    if not parts:
        return None, False
    named, others = {}, None
    for p in parts:
        m = _TOKEN.match(p)
        if not m:
            return None, False
        seat, val = m.group(1), m.group(2).lower()
        if val not in allowed:
            return None, False
        if seat.lower() == "others":
            if others is not None:
                return None, False
            others = val
        else:
            seat = seat.upper()
            if seat in named and named[seat] != val:
                return None, False
            named[seat] = val
    expanded = False
    if others is not None:
        rest = [s for s in SEATS if s not in named]
        if not rest:
            return None, False
        named.update({s: others for s in rest})
        expanded = True
    return {s: named[s] for s in SEATS if s in named}, expanded


def parse(text, text_type):
    """Returns (parsed output, {rule: [group, ...]} for the rules applied to this text)."""
    d = json.loads(text)
    applied = {r: [] for r in RULES}
    for gk, g in d["groups"].items():
        allowed = set(GROUPS[gk]["states"]) | {"not_mentioned"}
        if text_type in NO_DISCUSSION and g.get("detail_change") == "yes":
            g["detail_change"] = "no"
            applied["detail_change_forced_no"].append(gk)
        if g["state"] != "per_seat":
            if (g.get("per_seat") or "").strip():
                applied["per_seat_dropped"].append(gk)
            g["per_seat"], g["per_seat_map"] = "", {}
            continue
        seats, expanded = parse_seats(g.get("per_seat"), allowed)
        if seats is None:
            g["state"], g["per_seat"], g["per_seat_map"] = MISSING, "", {}
            applied["group_missing"].append(gk)
            continue
        if expanded:
            applied["others_expanded"].append(gk)
        g["per_seat_map"] = seats
        g["per_seat"] = "; ".join(f"{s}={v}" for s, v in seats.items())
    return d, applied


def read(path, requests_path, with_rules=False):
    """{custom_id: parsed output} for one judge responses file (only succeeded results). With with_rules,
    also {custom_id: {rule: [groups]}}."""
    types = {}
    for line in open(requests_path, encoding="utf-8"):
        r = json.loads(line)
        types[r["custom_id"]] = r["text_type"]
    out, rules = {}, {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["result_type"] == "succeeded":
            out[r["custom_id"]], rules[r["custom_id"]] = parse(r["text"], types[r["custom_id"]])
    return (out, rules) if with_rules else out
