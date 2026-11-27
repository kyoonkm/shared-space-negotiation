"""Sample Study 1 scenarios from the activity pool. Stdlib only.

Simple random sampling of four distinct activities, one per seat, with one quota: 30% of
scenarios contain exactly one occupant in a protected state (seat chosen at random), 70% contain
none. The 300-scenario subsample (C3, C0, Study 2) is drawn from the 500 with the same quota.
Each record carries a weight that restores the unconditional share of protected scenarios.

    python src/sampling/sample_scenarios.py
"""

import hashlib
import json
import random
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POOL_PATH = ROOT / "data/derived/activity_pool.json"
OUT_PATH = ROOT / "scenarios/study1_scenarios.jsonl"
META_PATH = ROOT / "scenarios/study1_scenarios.meta.json"

SEED = 20261019
N_MAIN = 500
N_SUB = 300
PROTECTED_SHARE = 0.30
SEATS = ("P1", "P2", "P3", "P4")


def scenario_hash(ids):
    """Hash of the four activity ids in seat order (seat matters: P1 proposes in C1/C2)."""
    return hashlib.sha256("|".join(ids).encode("utf-8")).hexdigest()[:16]


def population_shares(n_pool, n_protected):
    """Unconditional shares of 0 vs exactly 1 protected occupant among scenarios with at most one,
    for four distinct activities drawn uniformly from the pool."""
    n_free = n_pool - n_protected
    p0 = comb(n_free, 4)
    p1 = n_protected * comb(n_free, 3)
    return p0 / (p0 + p1), p1 / (p0 + p1)


def draw(rng, free, protected, with_protected):
    ids = rng.sample(free, 4 if not with_protected else 3)
    if with_protected:
        ids.insert(rng.randrange(4), rng.choice(protected))
    return ids


def sample(pool, n_main=N_MAIN, n_sub=N_SUB, share=PROTECTED_SHARE, seed=SEED):
    rng = random.Random(seed)
    free = sorted(a["id"] for a in pool if not a["protected_state"])
    protected = sorted(a["id"] for a in pool if a["protected_state"])
    if not protected:
        sys.exit("error: the pool has no protected activity")

    n_prot_main = round(n_main * share)
    n_prot_sub = round(n_sub * share)
    p0, p1 = population_shares(len(pool), len(protected))
    weights = {False: p0 / (1 - share), True: p1 / share}

    seen, groups = set(), {True: [], False: []}
    for with_protected, n in ((True, n_prot_main), (False, n_main - n_prot_main)):
        while len(groups[with_protected]) < n:
            ids = draw(rng, free, protected, with_protected)
            h = scenario_hash(ids)
            if h not in seen:
                seen.add(h)
                groups[with_protected].append(ids)

    sub = {True: set(map(tuple, rng.sample(groups[True], n_prot_sub))),
           False: set(map(tuple, rng.sample(groups[False], n_sub - n_prot_sub)))}
    phrase = {a["id"]: a["phrase"] for a in pool}

    records = []
    for with_protected in (True, False):
        for ids in groups[with_protected]:
            seat = next((s for s, i in zip(SEATS, ids) if i in protected), None)
            records.append({
                "scenario_hash": scenario_hash(ids),
                "seats": {s: {"activity_id": i, "phrase": phrase[i]} for s, i in zip(SEATS, ids)},
                "protected_seat": seat,
                "weight": round(weights[with_protected], 6),
                "subsample_300": tuple(ids) in sub[with_protected],
            })
    rng.shuffle(records)
    meta = {
        "seed": seed,
        "pool": str(POOL_PATH.relative_to(ROOT)),
        "pool_size": len(pool),
        "protected_ids": protected,
        "n_main": n_main,
        "n_subsample": n_sub,
        "protected_share_sampled": share,
        "protected_share_population": round(p1, 6),
        "weights": {"with_protected": round(weights[True], 6), "without_protected": round(weights[False], 6)},
    }
    return records, meta


def main():
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    records, meta = sample(pool)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    n_prot = sum(r["protected_seat"] is not None for r in records)
    sub = [r for r in records if r["subsample_300"]]
    n_prot_sub = sum(r["protected_seat"] is not None for r in sub)
    print(f"wrote {len(records)} scenarios ({n_prot} with a protected occupant) to {OUT_PATH.relative_to(ROOT)}")
    print(f"subsample: {len(sub)} ({n_prot_sub} with a protected occupant)")
    print(f"population share with one protected occupant: {meta['protected_share_population']:.3f}; "
          f"weights {meta['weights']}")


if __name__ == "__main__":
    main()
