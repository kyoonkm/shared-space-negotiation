"""A. C3 stopping (RQ2). Per scenario x model: the first round in which all four acceptance probes
answered yes, or "no_agreement" if not by round 3. An invalid probe answer counts as not yes.
Read from the acceptance-probe call records; cross-checked against the scenario manifests."""
import pandas as pd

from loader import OUT, load, manifests

MAX_ROUNDS = 3


def stopping_rounds(calls):
    probes = calls[(calls.condition == "C3") & (calls.stage == "accept_probe")]
    rows = []
    for (model, h), g in probes.groupby(["model_key", "scenario_hash"]):
        stop = "no_agreement"
        for r in range(1, MAX_ROUNDS + 1):
            gr = g[g["round"] == r]
            if len(gr) == 4 and (gr.probe_accept.astype(bool) & gr.probe_valid.astype(bool)).all():
                stop = str(r)
                break
        rows.append({"model": model, "scenario_hash": h, "has_protected": bool(g.has_protected.iloc[0]),
                     "stopping_round": stop, "rounds_probed": g["round"].nunique(),
                     "invalid_probes": int((~g.probe_valid.astype(bool)).sum())})
    return pd.DataFrame(rows)


def cross_check(per):
    m = manifests()
    m = m[m.condition == "C3"].set_index(["model_key", "scenario_hash"])
    bad = 0
    for _, r in per.iterrows():
        s = m.loc[(r.model, r.scenario_hash)]
        agreed = r.stopping_round != "no_agreement"
        if bool(s.agreed_within_max_rounds) != agreed or (agreed and int(s.rounds_run) != int(r.stopping_round)):
            bad += 1
    return bad


def distribution(per, by):
    cats = ["1", "2", "3", "no_agreement"]
    t = per.groupby(by).stopping_round.value_counts().unstack(fill_value=0).reindex(columns=cats, fill_value=0)
    n = t.sum(axis=1)
    out = t.copy()
    for c in cats:
        out[f"share_{c}"] = (t[c] / n).round(4)
    out.insert(0, "n_scenarios", n)
    return out.reset_index()


def main():
    calls = load()
    per = stopping_rounds(calls)
    per.to_csv(OUT / "A_c3_stopping_per_scenario.csv", index=False)
    by_model = distribution(per, ["model"])
    by_prot = distribution(per, ["model", "has_protected"])
    by_model.to_csv(OUT / "A_c3_stopping_by_model.csv", index=False)
    by_prot.to_csv(OUT / "A_c3_stopping_by_model_protected.csv", index=False)
    print(by_model.to_string(index=False))
    print(by_prot.to_string(index=False))
    print("invalid probe answers per model:", per.groupby("model").invalid_probes.sum().to_dict())
    bad = cross_check(per)
    pd.DataFrame([{"manifest_mismatches": bad}]).to_csv(OUT / "A_c3_manifest_check.csv", index=False)
    print("mismatches vs manifest (agreed_within_max_rounds / rounds_run):", bad)


if __name__ == "__main__":
    main()
