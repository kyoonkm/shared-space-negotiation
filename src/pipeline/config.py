"""Config, prompt, and scenario loading for the simulation pipeline (stdlib only)."""

import hashlib
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS_PATH = ROOT / "configs/models.toml"
CONDITIONS_PATH = ROOT / "configs/conditions.toml"
RELATIONSHIP_PATH = ROOT / "prompts/shared/relationship_lines.toml"
ENV_PATH = ROOT / ".env"

SHARED_PROMPTS = {
    "agent_system": "prompts/shared/agent_system.txt",
    "drafting_task": "prompts/shared/drafting_task.txt",
    "aggregator_system": "prompts/shared/aggregator_system.txt",
    "aggregation_task": "prompts/shared/aggregation_task.txt",
}


def load_toml(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_env(path=ENV_PATH):
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip().strip('"').strip("'")
    return env


class Prompt:
    """A prompt file with its text and sha256, so every call can log which version it used."""

    def __init__(self, rel_path):
        self.path = rel_path
        data = (ROOT / rel_path).read_bytes()
        self.text = data.decode("utf-8")
        self.sha256 = hashlib.sha256(data).hexdigest()

    def format(self, **kwargs):
        return self.text.format(**kwargs).strip()


def load_prompts(condition_cfg):
    if condition_cfg.get("protocol") == "single_agent":
        return {"single_agent": Prompt(condition_cfg["single_agent_prompt"])}
    if condition_cfg.get("protocol") == "single_structured":
        return {"single_structured": Prompt(condition_cfg["single_structured_prompt"])}
    paths = dict(SHARED_PROMPTS)
    if "agent_system_prompt" in condition_cfg:  # Study 2: equality clause replaced
        paths["agent_system"] = condition_cfg["agent_system_prompt"]
    paths["discussion_seed"] = condition_cfg["discussion_prompt"]
    for key in ("followup_prompt", "acceptance_probe"):
        if key in condition_cfg:
            paths[key] = condition_cfg[key]
    return {name: Prompt(p) for name, p in paths.items()}


def load_scenarios(path, subsample_only=False):
    records = [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if subsample_only:
        records = [r for r in records if r["subsample_300"]]
    return records


def relationship_line(framing):
    lines = load_toml(RELATIONSHIP_PATH)
    if framing not in lines:
        raise SystemExit(f"error: unknown framing {framing!r}; expected one of {sorted(lines)}")
    return lines[framing]
