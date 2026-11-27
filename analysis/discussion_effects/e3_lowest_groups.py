"""Probability of being the most disadvantaged occupant, lone-preference
holders vs non-holders, from e3_lowest.csv (E3 data). Ratio of sums, cluster bootstrap."""
import csv
import random
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs/discussion_effects"
rows = [r for r in csv.DictReader(open(OUT / "e3_lowest.csv")) if r["attribute"] == "unique_holder"]
# Study 2 held-out runs (s2_lowest.csv, written from s2_holdout.build()); also pooled over both arms as "S2".
s2 = list(csv.DictReader(open(OUT / "s2_lowest.csv")))

cells = defaultdict(dict)  # (condition, model) -> scenario -> (obs_w, holders, eligible)
for r in rows:
    n = float(r["eligible"]); h = float(r["expected"]) * n; o = float(r["observed"])
    cells[(r["condition"], r["model"])][r["scenario_hash"]] = (o, h, n)
for r in s2:
    n = float(r["eligible"]); h = float(r["expected"]) * n; o = float(r["observed"])
    cells[(r["condition"], r["model"])][r["scenario_hash"]] = (o, h, n)
    cells[("S2", r["model"])][(r["condition"], r["scenario_hash"])] = (o, h, n)
for cond in {c for c, _ in cells}:
    pooled = {}
    for (c, m), d in cells.items():
        if c == cond:
            for sh, v in d.items():
                pooled.setdefault(sh, []).append(v)
    cells[(cond, "pooled")] = pooled


def stat(items):
    o = sum(v[0] for v in items); h = sum(v[1] for v in items); n = sum(v[2] for v in items)
    a = o / h; b = (len(items) - o) / (n - h)
    return a, b, a - b


def flat(d, keys):
    out = []
    for k in keys:
        v = d[k]
        out.extend(v if isinstance(v, list) else [v])
    return out


with open(OUT / "e3_lowest_groups.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["condition", "model", "holders", "holders_lo", "holders_hi", "non_holders",
                "non_holders_lo", "non_holders_hi", "diff", "diff_lo", "diff_hi"])
    for (cond, model) in sorted(cells):
        d = cells[(cond, model)]; keys = list(d)
        est = stat(flat(d, keys))
        rng = random.Random(42); boot = []
        for _ in range(2000):
            boot.append(stat(flat(d, [rng.choice(keys) for _ in keys])))
        ci = []
        for i in range(3):
            v = sorted(b[i] for b in boot); ci.append((v[49], v[1949]))
        w.writerow([cond, model] + [x for i in range(3) for x in (est[i], ci[i][0], ci[i][1])])
        print(cond, model, " ".join(f"{100*est[i]:.1f} [{100*ci[i][0]:.1f}, {100*ci[i][1]:.1f}]" for i in range(3)))
