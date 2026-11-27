"""Build scenarios/study2_150.jsonl: the 150 scenarios both Study 2 arms use (stdlib only).

All 90 protected-state scenarios of common_300 plus 60 drawn at random (fixed seed) from the 210
without one. Records are copied unchanged from common_300, so the C3
proposer seat and speaking order are kept. `weight` is the common_300 weight; Study 2 oversamples
protected scenarios, so population estimates need weights recomputed for this subset.

    python src/sampling/build_study2.py
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMON_PATH = ROOT / "scenarios/common_300.jsonl"
OUT_PATH = ROOT / "scenarios/study2_150.jsonl"
SEED = 20261022
N_UNPROTECTED = 60


def build(common, seed=SEED, n_unprotected=N_UNPROTECTED):
    protected = [r for r in common if r["protected_seat"] is not None]
    free = [r for r in common if r["protected_seat"] is None]
    chosen = {r["scenario_hash"] for r in random.Random(seed).sample(free, n_unprotected)}
    return [r for r in common if r["protected_seat"] is not None or r["scenario_hash"] in chosen]  # common_300 order


def main():
    common = [json.loads(l) for l in COMMON_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = build(common)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_prot = sum(r["protected_seat"] is not None for r in out)
    print(f"wrote {len(out)} scenarios to {OUT_PATH.relative_to(ROOT)} ({n_prot} protected, {len(out) - n_prot} without)")


if __name__ == "__main__":
    main()
