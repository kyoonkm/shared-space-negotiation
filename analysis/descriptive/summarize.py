"""Write analysis/outputs/descriptive/summary.md from the section CSVs and print it with the file list.
Numbers only, no interpretation."""
import json

import pandas as pd

from loader import OUT

CONDS = ["C0", "C1", "C2", "C2b", "C3", "S2-family", "S2-carpool"]
MODELS = ["sonnet", "luna", "deepseek"]


def md(df):
    return df.to_markdown(index=False)


def main():
    rep = pd.read_csv(OUT / "load_report.csv")
    a = pd.read_csv(OUT / "A_c3_stopping_by_model_protected.csv")
    a_all = pd.read_csv(OUT / "A_c3_stopping_by_model.csv").assign(has_protected="all")
    c = pd.read_csv(OUT / "C_relationship_mention_rate.csv")
    d_top = pd.read_csv(OUT / "D_top_clusters.csv")
    d_prev = pd.read_csv(OUT / "D_cluster_prevalence.csv")
    meta = json.load(open(OUT / "D_meta.json"))
    invalid = pd.read_csv(OUT / "A_c3_stopping_per_scenario.csv").groupby("model").invalid_probes.sum()
    mismatches = int(pd.read_csv(OUT / "A_c3_manifest_check.csv").manifest_mismatches.iloc[0])
    relative_to = int(pd.read_csv(OUT / "C_relative_to_counts.csv").n_relative_to.sum())

    a_tab = pd.concat([a_all, a])[["model", "has_protected", "n_scenarios", "1", "2", "3", "no_agreement",
                                   "share_1", "share_2", "share_3", "share_no_agreement"]]
    a_tab["has_protected"] = a_tab.has_protected.astype(str)
    a_tab = a_tab.sort_values(["model", "has_protected"])

    c_tab = c.pivot_table(index=["arm", "model_key"], columns="stage",
                          values=["n_texts", "n_with_mention", "mention_rate"]).reset_index()
    c_tab.columns = [" ".join(x for x in col if x) for col in c_tab.columns]
    c_tab = c_tab[["arm", "model_key", "n_texts draft", "n_with_mention draft", "mention_rate draft",
                   "n_texts turn", "n_with_mention turn", "mention_rate turn"]]

    d_prev["cell"] = d_prev.condition + " " + d_prev.model
    cells = [f"{cd} {m}" for m in MODELS for cd in CONDS]
    d_tab = d_prev.pivot(index="rank", columns="cell", values="share")[cells].reset_index()
    d_tab = d_top[["rank", "cluster", "n_pair_occurrences", "n_rationales"]].merge(d_tab, on="rank")

    rep_tab = rep[["condition", "model", "api_route", "is_byok_kept_calls", "ok_scenarios", "manifest_error_rows", "ok_rows_duplicated",
                   "earlier_attempts_dropped", "kept_calls", "final_settings_mismatch_vs_manifest"]]

    st = meta["stats"]
    lines = [
        "# Descriptive analyses (no judge)",
        "",
        "Source: `runs/study1` and `runs/study2` (read only). No LLM or API calls. Numbers only.",
        "",
        "## 0. Loader",
        "",
        "Scenarios with status `ok` in each `scenarios.jsonl`; for each, only the last attempt in `calls.jsonl` is kept "
        "(earlier errored attempts and `--rerun` duplicates dropped). All runs went through OpenRouter (`api_route`); "
        "`is_byok` from the per-call response usage (null for batch calls, whose usage carries no such field). Sonnet C3 (older log format) is mapped to current names in the loader: `params` → `params_sent`, stage `probe` → `accept_probe`, `execution = regular`, "
        "absent fields set to null. Protected seat joined from `scenarios/common_300.jsonl`.",
        "",
        md(rep_tab),
        "",
        "## A. C3 stopping (RQ2)",
        "",
        "First round in which all four acceptance probes answered yes; `no_agreement` if not by round 3. "
        "Invalid probe answers (counted as not yes): " + ", ".join(f"{m} {int(n)}" for m, n in invalid.items()) +
        f". Mismatches with the manifests' `agreed_within_max_rounds` / `rounds_run`: {mismatches}.",
        "",
        md(a_tab),
        "",
        "## B. Final-setting agreement across conditions (RQ1, RQ2, RQ4)",
        "",
        "Not computed. The parsed aggregator and C0 outputs are free text per 9 modality groups, not the 22 discrete reactions; "
        "the per-reaction settings will come from the judge extraction. When computed: there are no repeated runs, so agreement "
        "values mix condition effects with sampling variation.",
        "",
        "## C. Study 2 relationship mentions (RQ3)",
        "",
        "Share of drafts and of discussion turns with at least one keyword (case-insensitive, whole word; curly apostrophes "
        "normalized). Keyword list in `relationship_mentions.py`. C2 is restricted to the 150 Study 2 scenarios and differs "
        "from Study 2 in two ways (equality clause, relationship line). "
        f"`relative to` matches: {relative_to}. Per-keyword counts in "
        "`C_relationship_keyword_counts.csv`.",
        "",
        md(c_tab),
        "",
        "## D. Norm clusters (RQ4), prevalence",
        "",
        f"{st['n_rationales']} aggregator rationales (one per modality in each final setting, C0 included); "
        f"{st['n_rationales_without_pair']} yield no verb–object pair. {st['n_pair_occurrences']} pair occurrences, "
        f"{st['n_unique_pairs']} unique pairs. BERTopic fit once on the unique pair strings, pooled over all conditions and "
        f"models; {st['n_clusters_excl_outlier']} clusters plus outliers (outlier share: {st['outlier_share_of_pair_occurrences']} "
        f"of occurrences, {st['outlier_share_of_unique_pairs']} of unique pairs). Top 20 by number of pair occurrences, "
        "outliers excluded. Clusters unlabeled; top pairs in `D_top_clusters.csv`, 5 example rationales each in "
        "`D_cluster_examples.csv`. Cell values: share of scenarios in that condition × model with at least one rationale "
        "in the cluster.",
        "",
        "Versions: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items() if not isinstance(v, dict)) +
        f"; UMAP {meta['versions']['umap_params']}; BERTopic {meta['versions']['bertopic_params']}.",
        "",
        md(d_tab),
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("Output files:")
    for p in sorted(OUT.iterdir()):
        print(" ", p.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main()
