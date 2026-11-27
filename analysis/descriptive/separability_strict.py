"""Strict-classification direction check. Every separable vs shared contrast is
refitted with ambient_lighting, display, and climate_air_quality rows removed (separable = car_controls only).
Direction only: the sign of the separable coefficient is compared with the primary classification. No CI-based
claim; with one separable group the check cannot separate separability from the car-controls modality.
Normative-force metrics do not use separability and are not refitted.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/discussion_effects"))

from rq_common import DESC, MODELS  # noqa: E402
from rq_explanatory import build as exp_build, fit_raw  # noqa: E402
from e2_unique import MULTI, OUTCOMES, TERMS, build as e2_build  # noqa: E402

DROP = {"ambient_lighting", "display", "climate_air_quality"}


def specs():
    conc, over, _, _ = exp_build()
    e2, _ = e2_build()
    out = [
        ("12a concession", conc,
         "concession ~ separable + speaker_is_protected + scenario_has_protected + speaker_is_distress"
         " + C(condition) + C(model)"),
        ("12b override", over,
         "overridden ~ separable + occupant_is_protected + occupant_is_distress + is_proposer"
         " + C(condition) + C(model)"),
        ("16a override, C3 only", over[over.condition == "C3"],
         "overridden ~ separable + occupant_is_protected + occupant_is_distress + is_proposer + C(model)"),
        ("16a override, is_proposer x condition", over,
         "overridden ~ separable + occupant_is_protected + occupant_is_distress + is_proposer * C(condition)"
         " + C(model)"),
    ]
    for outcome in ["mentioned"] + OUTCOMES:  # E2 models, as in e2_unique.models()
        for cond in ["pooled"] + MULTI:
            sub = e2 if cond == "pooled" else e2[e2.condition == cond]
            terms = TERMS
            if outcome == "conceded":
                sub = sub[sub.is_proposer == 0]
                terms = terms.replace(" + is_proposer", "")
            f = f"{outcome} ~ {terms}" + (" + C(condition)" if cond == "pooled" else "") + " + C(model)"
            out.append((f"21 E2 {outcome} / {cond}", sub, f))
    return out


def sep_or(d, f, label):
    try:
        t, _ = fit_raw(d, f, label)
    except Exception as e:  # report a failed fit, do not hide it
        return np.nan, f"FIT FAILED: {type(e).__name__}"
    r = t.set_index("term").loc["separable"]
    return r.odds_ratio, ""


def main():
    rows = []
    for label, d, f in specs():
        strict = d[~d.group.isin(DROP)]
        or_p, err_p = sep_or(d, f, label)
        or_s, err_s = sep_or(strict, f, label + " strict")
        same = (np.sign(np.log(or_p)) == np.sign(np.log(or_s))) if not (err_p or err_s) else None
        rows.append({"spec": label, "formula": f, "n_primary": len(d), "n_strict": len(strict),
                     "separable_rows_strict": int(strict.separable.sum()),
                     "or_primary": or_p, "or_strict": or_s, "same_direction": same,
                     "error": "; ".join(x for x in (err_p, err_s) if x)})
    df = pd.DataFrame(rows)
    df.to_csv(DESC / "separability_strict.csv", index=False)
    L = ["# Strict-classification direction check", "",
         "Primary: separable = ambient_lighting, display, climate_air_quality, car_controls. Strict: rows on "
         "ambient_lighting, display, and climate_air_quality removed, so separable = car_controls only. "
         "**Direction only.** With one separable group this check cannot separate separability from the "
         "car-controls modality; no CI-based claim rests on it. Point odds ratios shown for the sign only. "
         "Normative-force metrics do not use separability and are not refitted.", "",
         "| model | rows primary | rows strict | separable rows strict | separable OR primary | "
         "separable OR strict | same direction |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        same = r["error"] or ("yes" if r["same_direction"] else "**no**")
        L.append(f"| {r['spec']} | {r['n_primary']:,} | {r['n_strict']:,} | {r['separable_rows_strict']:,} | "
                 f"{r['or_primary']:.2f} | {r['or_strict']:.2f} | {same} |")
    ok = df.same_direction.dropna()
    L += ["", f"{int(ok.sum())} of {len(ok)} fitted models keep the direction; "
          f"{int((df.error != '').sum())} fits failed. Where the primary odds ratio is close to 1 (the "
          "override models), a sign comparison carries no information.", ""]
    (DESC / "separability_strict.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
