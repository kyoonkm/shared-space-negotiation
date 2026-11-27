"""Shared pieces of the judge step: condition-blind text, occupant list, discussion context, the rendered
extraction prompt, and the output schema. No API calls. Used by the hand-coding sample and the judge run,
so both see exactly the same inputs."""
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/descriptive"))
sys.path.insert(0, str(ROOT / "src/pipeline"))
from loader import read_jsonl  # noqa: E402
from protocol import strip_self_label  # noqa: E402

DECISION_SPACE = tomllib.loads((ROOT / "configs/decision_space.toml").read_text(encoding="utf-8"))
GROUPS = DECISION_SPACE["group"]
SEATS = DECISION_SPACE["seats"]
PROMPT_PATH = ROOT / "prompts/judge/extract_settings.txt"
SCHEMA_PATH = ROOT / "prompts/judge/extract_settings.schema.json"

# Fixed template wording of the scaffolded prompt (Appendix A: "I AGREE" if you accept it as-is; "I AGREE,
# but could we adjust..." for modifications; "I DISAGREE"), case-sensitive as in the prompt, with optional
# brackets and the punctuation that directly follows. Only the wording is removed; the content stays.
# Order matters: longer forms first.
_P = r"[\s.,:;!?\u2014\u2013-]*"
TEMPLATE = re.compile("|".join([
    # "adjust" is template wording only when nothing follows it but punctuation; otherwise it is content
    r"\[?\bI AGREE\b\]?\s*,?\s*but could we adjust(?=\s*(?:\.\.\.|\u2026|[?:\u2014\u2013-]))" + _P,
    r"\[?\bI AGREE\b\]?\s*,?\s*but could we\s+",
    r"\[?\bI AGREE\b\]?\s*,?\s*but\s+",
    r"\[?\bI DISAGREE\b\]?(?:\s*,?\s*because\b)?" + _P,
    r"\[?\bI AGREE\b\]?" + _P,
    r"\bbut could we adjust(?=\s*(?:\.\.\.|\u2026|[?:\u2014\u2013-]))" + _P,
]))


def blind(text):
    out = TEMPLATE.sub(" ", text or "")
    out = re.sub(r"[ \t]{2,}", " ", out).strip().lstrip(".,:;!\u2014\u2013- ").strip()
    return out[:1].upper() + out[1:] if out else out


def scenarios():
    return {r["scenario_hash"]: r for r in read_jsonl(ROOT / "scenarios/common_300.jsonl")}


def occupants(scenario):
    lines = []
    for seat in SEATS:
        s = scenario["seats"][seat]
        tag = " (protected occupant)" if scenario.get("protected_seat") == seat else ""
        lines.append(f"Person {seat[1:]}: {s['phrase']}{tag}")
    if not scenario.get("protected_seat"):
        lines.append("No occupant is in a protected state.")
    return "\n".join(lines)


def shared_text(call):
    """A draft or turn as the other agents saw it: the agent's own copied label stripped."""
    return strip_self_label(call["response_text"] or "", call["speaker"])


def ordered_turns(g):
    """Turns of one scenario run in speaking order: round, then position in the seat order."""
    order = {s: i for i, s in enumerate(g.iloc[0]["seat_order"])}
    t = g[g.stage == "turn"].copy()
    t["_pos"] = t.speaker.map(order)
    return t.sort_values(["round", "_pos"])


def discussion_before(g, turn_index=None):
    """Opening proposal plus all turns before the target turn (None: the whole discussion). Blinded,
    no round labels."""
    proposer = g.iloc[0]["proposer_seat"]
    draft = g[(g.stage == "draft") & (g.speaker == proposer)].iloc[0]
    lines = [f"Person {proposer[1:]} (opening proposal): {blind(shared_text(draft))}"]
    for idx, t in ordered_turns(g).iterrows():
        if idx == turn_index:
            break
        lines.append(f"Person {t.speaker[1:]}: {blind(shared_text(t))}")
    return "\n\n".join(lines)


def render_decision_space():
    reactions = {}
    for r in DECISION_SPACE["reaction"]:
        reactions.setdefault(r["modality"], []).append(r["label"])
    lines = []
    for key, g in GROUPS.items():
        lines.append(f"- {key} ({g['label']}; covers: {', '.join(reactions[key])}): "
                     f"states {' / '.join(g['states'])}")
    return "\n".join(lines)


def render_prompt(scenario, discussion, target_person, target_text):
    """target_person: e.g. "Person 2", or "Final setting" for aggregator and C0 outputs."""
    template = PROMPT_PATH.read_text(encoding="utf-8")
    return template.format(decision_space=render_decision_space(), occupants=occupants(scenario),
                           discussion=discussion or "(none)", target_person=target_person,
                           target_text=blind(target_text))


def schema():
    groups = {}
    for key, g in GROUPS.items():
        state = list(g["states"]) + ["not_mentioned"]
        groups[key] = {
            "type": "object",
            "properties": {
                "state": {"type": "string", "enum": state + ["per_seat"]},
                "per_seat": {"type": "string",
                             "description": 'Empty "" unless state is per_seat; then "P1=<state>; P3=<state>" '
                                            "(seats not mentioned omitted), states from: " + ", ".join(g["states"])},
                "detail_change": {"type": "string", "enum": ["yes", "no"]},
            },
            "required": ["state", "per_seat", "detail_change"],
            "additionalProperties": False,
        }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "extract_settings",
        "type": "object",
        "properties": {
            "groups": {"type": "object", "properties": groups, "required": list(GROUPS),
                       "additionalProperties": False},
            "endorses_whole_current_proposal": {"type": "string", "enum": ["yes", "no"]},
            "refers_to_protected_state": {"type": "string", "enum": ["yes", "no"]},
        },
        "required": ["groups", "endorses_whole_current_proposal", "refers_to_protected_state"],
        "additionalProperties": False,
    }


if __name__ == "__main__":
    SCHEMA_PATH.write_text(json.dumps(schema(), indent=2) + "\n", encoding="utf-8")
    print("wrote", SCHEMA_PATH.relative_to(ROOT))
