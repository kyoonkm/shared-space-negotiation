"""Shared pieces of the RQ1 and RQ3 analyses: judge-output loading, scenario metadata, and the cluster
bootstrap. Read-only on runs/. No API calls, no mixed-effects models.

Rates are a ratio of sums over the resampled scenarios. Every CI resamples scenarios with replacement, so
turns and modality groups inside a scenario stay together. The pooled-across-models bootstrap reuses the
same scenario draw for all three models, so model is not treated as independent.
"""
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/judge"))
import judge_parse  # noqa: E402

RUN = ROOT / "runs/judge/extract_settings_v5"
OUT = ROOT / "analysis/outputs"
DESC = OUT / "descriptive"
MODELS = ["sonnet", "luna", "deepseek"]

# Display names for conditions: figures and tables only. Data, logs, and code identifiers
# keep the code names. One mapping, one order, used everywhere.
COND_LABEL = {"C0": "Single", "C1": "Scaffolded", "C2": "Neutral", "C2b": "Advocacy",
              "C3": "Multi-round", "S2-family": "Family", "S2-carpool": "Carpool"}
COND_ORDER = list(COND_LABEL)
ARM_LABEL = {"family": "Family", "carpool": "Carpool"}
COND_MAPPING_NOTE = ("Condition names in figures and tables: "
                     + ", ".join(f"{k} = {v}" for k, v in COND_LABEL.items())
                     + ". Code names are kept in the data and the logs.")


def clabel(c):
    """Display name for a condition or Study 2 arm; unknown values pass through unchanged."""
    return COND_LABEL.get(c, ARM_LABEL.get(c, c))


def corder(conds):
    """The given conditions in the fixed display order."""
    return [c for c in COND_ORDER if c in set(conds)]
GROUPS = tomllib.loads((ROOT / "configs/decision_space.toml").read_text())["group"]
SHARED = [k for k, g in GROUPS.items() if not g["separable"]]
ALL_GROUPS = list(GROUPS)
NOT_STATED = {"not_mentioned", "per_seat", judge_parse.MISSING}
N_BOOT, SEED, SMALL = 2000, 20261029, 10


def scenarios(name):
    """{hash: record} for one scenario file."""
    return {json.loads(l)["scenario_hash"]: json.loads(l)
            for l in open(ROOT / "scenarios" / name, encoding="utf-8") if l.strip()}


def judge_outputs(conditions):
    """(meta, parsed, sealed_ids, n_failed) for the given conditions. Includes the unsealed hand-coding
    turns; their per-turn outputs are never printed."""
    meta = {c: r for c, r in ((json.loads(l)["custom_id"], json.loads(l))
                              for l in open(RUN / "requests.jsonl", encoding="utf-8"))
            if r["condition"] in conditions}
    parsed, sealed, failed = {}, set(), 0
    for fname in ("responses.jsonl", "sealed_hand150.jsonl"):
        for line in open(RUN / fname, encoding="utf-8"):
            r = json.loads(line)
            m = meta.get(r["custom_id"])
            if m is None:
                continue
            if r["result_type"] != "succeeded":
                failed += 1
                continue
            assert r["custom_id"] not in parsed, "a text judged twice in one analysis"
            parsed[r["custom_id"]], _ = judge_parse.parse(r["text"], m["text_type"])
            if fname.startswith("sealed"):
                sealed.add(r["custom_id"])
    return meta, parsed, sealed, failed


def index(meta, parsed, text_type):
    """{(condition, model, hash, speaker): groups} for one text type."""
    return {(m["condition"], m["model"], m["scenario_hash"], m["speaker"]): parsed[c]["groups"]
            for c, m in meta.items() if m["text_type"] == text_type and c in parsed}


class Boot:
    """One scenario draw shared by every rate and difference computed from it."""

    def __init__(self, hashes, seed=SEED, n_boot=N_BOOT):
        self.hashes = list(hashes)
        self.idx = np.random.default_rng(seed).integers(0, len(self.hashes), (n_boot, len(self.hashes)))

    def arrays(self, sub, num_col, den_mask=None):
        d = sub if den_mask is None else sub[den_mask]
        g = d.groupby("scenario_hash")
        den = g.size().reindex(self.hashes, fill_value=0).to_numpy(float)
        num = g[num_col].sum().reindex(self.hashes, fill_value=0).to_numpy(float)
        return num, den

    def _boot(self, num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            return num[self.idx].sum(1) / den[self.idx].sum(1)

    def rate(self, sub, num_col, den_mask=None):
        num, den = self.arrays(sub, num_col, den_mask)
        lo, hi = ci(self._boot(num, den))
        return {"n": int(den.sum()), "k": int(num.sum()),
                "rate": num.sum() / den.sum() if den.sum() else np.nan, "lo": lo, "hi": hi,
                "scenarios": int((den > 0).sum())}

    def diff(self, sub_a, sub_b, num_col, den_mask_a=None, den_mask_b=None):
        """rate(a) - rate(b), paired on the shared scenario draw."""
        na, da = self.arrays(sub_a, num_col, den_mask_a)
        nb, db = self.arrays(sub_b, num_col, den_mask_b)
        ra = na.sum() / da.sum() if da.sum() else np.nan
        rb = nb.sum() / db.sum() if db.sum() else np.nan
        lo, hi = ci(self._boot(na, da) - self._boot(nb, db))
        return {"rate_a": ra, "rate_b": rb, "diff": ra - rb, "lo": lo, "hi": hi,
                "n_a": int(da.sum()), "n_b": int(db.sum()),
                "scenarios_both": int(((da > 0) & (db > 0)).sum())}


def ci(boot):
    if np.all(np.isnan(boot)):
        return np.nan, np.nan
    return tuple(np.nanpercentile(boot, [2.5, 97.5]))


def pct(v):
    return "–" if pd.isna(v) else f"{v:.1%}"


def rate_cell(r):
    return "–" if pd.isna(r["rate"]) else f"{r['rate']:.1%} [{r['lo']:.1%}, {r['hi']:.1%}]"


def diff_cell(r):
    return ("–" if pd.isna(r["diff"]) else
            f"{r['diff'] * 100:+.1f} pp [{r['lo'] * 100:+.1f}, {r['hi'] * 100:+.1f}]")


def null_sentence(d, lo, hi):
    """Fixed wording."""
    if pd.isna(d):
        return "no estimate"
    if lo <= 0 <= hi:
        return f"no detectable difference; differences below {lo * 100:+.1f} pp or above {hi * 100:+.1f} pp are ruled out"
    return f"{d * 100:+.1f} pp, 95% CI [{lo * 100:+.1f}, {hi * 100:+.1f}], excludes 0"


def flag(*ns):
    return "n<10" if min(ns) < SMALL else ""
