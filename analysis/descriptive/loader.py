"""Load every call record of the Study 1 and Study 2 runs into one table. Read-only on runs/.

Only runs/study1 and runs/study2 are read (not batchsmoke, s2probe, or explore). runs/robustness
(Single-structured) is read only once runs/robustness/FROZEN exists. The scenario
manifests (scenarios.jsonl) decide which scenarios count: status "ok". A scenario can have more than
one attempt in calls.jsonl (errored attempts, --rerun); only the last attempt is kept. An attempt
boundary is a repeated (stage, speaker, round) key within one scenario, in file order.

The Sonnet C3 run used an older log format. Its fields are mapped to the current names here; raw files
are not rewritten. Every run went through OpenRouter (Sonnet with BYOK); is_byok comes from usage.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
STUDIES = ("study1", "study2")
GATED_STUDIES = ("robustness",)  # read only after runs/<study>/FROZEN exists
OUT = ROOT / "analysis/outputs/descriptive"

# Older Sonnet C3 field names -> current names
OLD_FIELDS = {"params": "params_sent"}
OLD_STAGES = {"probe": "accept_probe"}
CURRENT_ONLY = ("model_returned", "execution", "batch_id", "custom_id", "batch_model_reported",
                "reasoning_text", "reasoning_tokens")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_old_format(condition, model_key):
    return condition == "C3" and model_key == "sonnet"


def normalize(rec):
    """Map one record of the older Sonnet C3 format to current field names."""
    rec = dict(rec)
    for old, new in OLD_FIELDS.items():
        if old in rec:
            rec[new] = rec.pop(old)
    if rec.get("stage") in OLD_STAGES:
        rec["stage"] = OLD_STAGES[rec["stage"]]
    for k in CURRENT_ONLY:
        rec.setdefault(k, None)
    if rec["execution"] is None:
        rec["execution"] = "regular"
    return rec


def studies():
    return STUDIES + tuple(s for s in GATED_STUDIES if (RUNS / s / "FROZEN").exists())


def run_folders():
    for study in studies():
        for cond_dir in sorted((RUNS / study).iterdir()):
            if not cond_dir.is_dir():  # e.g. the FROZEN marker
                continue
            for model_dir in sorted(cond_dir.iterdir()):
                if (model_dir / "calls.jsonl").exists():
                    yield study, cond_dir.name, model_dir.name, model_dir


def last_attempts(calls):
    """Split one scenario's calls (file order) into attempts; return the last one and the count."""
    attempts, seen = [[]], set()
    for c in calls:
        key = (c["stage"], c["speaker"], c["round"])
        if key in seen:
            attempts.append([])
            seen = set()
        seen.add(key)
        attempts[-1].append(c)
    return attempts[-1], len(attempts)


def scenario_info():
    """Protected seat per scenario, from the common 300 (not the per-run copy, absent in Sonnet C3)."""
    rows = read_jsonl(ROOT / "scenarios/common_300.jsonl")
    return {r["scenario_hash"]: r["protected_seat"] for r in rows}


def load(with_report=False):
    """All kept call records as one DataFrame. With with_report, also a per-folder load report."""
    protected = scenario_info()
    rows, report = [], []
    for study, condition, model_key, folder in run_folders():
        old = is_old_format(condition, model_key)
        manifest = read_jsonl(folder / "scenarios.jsonl")
        ok = {}
        for s in manifest:  # append-only: the last ok row wins
            if s["status"] == "ok":
                ok[s["scenario_hash"]] = s
        by_scen = {}
        n_raw = 0
        for c in read_jsonl(folder / "calls.jsonl"):
            n_raw += 1
            if old:
                c = normalize(c)
            by_scen.setdefault(c["scenario_hash"], []).append(c)
        n_dropped_attempts = n_err_kept = n_settings_mismatch = 0
        for h, s in ok.items():
            kept, n_att = last_attempts(by_scen.get(h, []))
            n_dropped_attempts += n_att - 1
            n_err_kept += sum(c.get("error") is not None for c in kept)
            for c in kept:
                if c["stage"] in ("aggregate", "single_agent", "single_structured") and c.get("settings") != s.get("settings"):
                    n_settings_mismatch += 1
                c["api_route"] = "openrouter"
                c["is_byok"] = (c.get("usage") or {}).get("is_byok")
                c["protected_seat"] = protected.get(h)
                c["has_protected"] = protected.get(h) is not None
                c["model_key"] = model_key
                c["condition"] = condition
                c["study"] = study
                rows.append(c)
        report.append({"study": study, "condition": condition, "model": model_key,
                       "raw_calls": n_raw, "manifest_rows": len(manifest),
                       "manifest_error_rows": sum(s["status"] != "ok" for s in manifest),
                       "ok_scenarios": len(ok),
                       "ok_rows_duplicated": sum(s["status"] == "ok" for s in manifest) - len(ok),
                       "earlier_attempts_dropped": n_dropped_attempts,
                       "kept_calls": sum(1 for r in rows if r["study"] == study and r["condition"] == condition
                                         and r["model_key"] == model_key),
                       "kept_calls_with_error": n_err_kept,
                       "final_settings_mismatch_vs_manifest": n_settings_mismatch,
                       "api_route": "openrouter",
                       "is_byok_kept_calls": sorted({str(r["is_byok"]) for r in rows if r["study"] == study
                                                     and r["condition"] == condition and r["model_key"] == model_key})})
    df = pd.DataFrame(rows)
    if with_report:
        return df, pd.DataFrame(report)
    return df


def manifests():
    """The kept (last ok) scenario record per study x condition x model, as one DataFrame."""
    protected = scenario_info()
    rows = []
    for study, condition, model_key, folder in run_folders():
        ok = {}
        for s in read_jsonl(folder / "scenarios.jsonl"):
            if s["status"] == "ok":
                ok[s["scenario_hash"]] = s
        for h, s in ok.items():
            s = dict(s, study=study, condition=condition, model_key=model_key,
                     protected_seat=protected.get(h), has_protected=protected.get(h) is not None,
                     api_route="openrouter")
            rows.append(s)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df, rep = load(with_report=True)
    rep.to_csv(OUT / "load_report.csv", index=False)
    print(rep.to_string(index=False))
    print(df.groupby(["condition", "model_key", "stage"]).size().unstack(fill_value=0).to_string())
