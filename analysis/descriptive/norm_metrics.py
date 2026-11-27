"""Norm-cluster metrics: prevalence by condition and model, origin,
and normative force, for the clusters tagged `norm` in data/norms/cluster_types.csv.

The BERTopic model is refit with the same seed and settings (its assignment is verified against
D_pair_clusters.csv) and then used with `transform` only to place draft and turn pairs in the existing
clusters. No refit on the new text, no interpretation.

  python analysis/descriptive/norm_metrics.py
"""
import json
import random
import sys

import numpy as np
import pandas as pd

from loader import OUT, ROOT, load
from norm_clusters import EMBEDDER, SEED, SPACY_MODEL, rationales, verb_object_pairs
from norm_clusters_label import STOPLIST, stopped
from rq_common import COND_MAPPING_NOTE, MODELS, clabel

TYPES = ROOT / "data/norms/cluster_types.csv"
TEXT_PAIRS = OUT / "D_text_pairs.csv"
FIG = OUT.parents[0] / "figures"
CONDS = ["C0", "C1", "C2", "C2b", "C3", "S2-family", "S2-carpool"]
MULTI = [c for c in CONDS if c != "C0"]
THEME_ORDER = ["perceptual protection", "attention and activity protection", "quiet and other-regarding",
               "aggregation and fairness", "physical comfort"]


def tags():
    if not TYPES.exists():
        sys.exit(f"missing {TYPES}")
    t = pd.read_csv(TYPES)
    t["type"] = t.type.str.strip().str.lower()
    return t[t.type == "norm"].copy()


def fit_and_assign():
    """Refit (verified), then transform the draft and turn pairs. Returns the two pair tables."""
    import spacy
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from umap import UMAP

    random.seed(SEED)
    np.random.seed(SEED)
    nlp = spacy.load(SPACY_MODEL, disable=["ner"])
    calls = load()
    rat = rationales(calls)
    rat["pairs"] = verb_object_pairs(nlp, rat.rationale.tolist())
    rat["rationale_id"] = range(len(rat))
    occ = (rat[["rationale_id", "pairs"]].explode("pairs").dropna(subset=["pairs"])
           .rename(columns={"pairs": "pair"}))
    occ = occ[~occ.pair.map(stopped)]
    uniq = sorted(occ.pair.unique())
    emb = SentenceTransformer(EMBEDDER)
    uemb = emb.encode(uniq, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    model = BERTopic(embedding_model=emb,
                     umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                                     random_state=SEED),
                     min_topic_size=10, calculate_probabilities=False)
    topics, _ = model.fit_transform(uniq, uemb)
    ref = pd.read_csv(OUT / "D_pair_clusters.csv")
    got = pd.DataFrame({"pair": uniq, "cluster": topics})
    assert got.equals(ref[["pair", "cluster"]].reset_index(drop=True)), \
        "the refit does not reproduce D_pair_clusters.csv"
    occ["cluster"] = occ.pair.map(dict(zip(uniq, topics)))
    occ = occ.merge(rat[["rationale_id", "condition", "model", "scenario_hash", "modality"]],
                    on="rationale_id")

    tp = pd.read_csv(TEXT_PAIRS)                      # same extraction, cached
    tp = tp[~tp.pair.map(stopped)]
    tuniq = sorted(tp.pair.unique())
    temb = emb.encode(tuniq, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    ttopics, _ = model.transform(tuniq, temb)         # transform only: no refit
    tp["cluster"] = tp.pair.map(dict(zip(tuniq, ttopics)))
    stats = {"rationale_pairs": len(occ), "text_pairs": len(tp),
             "text_unique_pairs": len(tuniq),
             "text_outlier_share": float(np.mean(np.array(ttopics) == -1)),
             "text_pairs_in_fitted_vocab": float(np.mean([p in set(uniq) for p in tuniq]))}
    return occ, tp, rat, stats


def main():
    norms = tags()
    occ, tp, rat, stats = fit_and_assign()
    keep = set(norms.cluster)
    occ_n, tp_n = occ[occ.cluster.isin(keep)], tp[tp.cluster.isin(keep)]

    calls = load()
    n_scen = (calls[calls.stage.isin(["aggregate", "single_agent"])]
              .groupby(["condition", "model_key"]).scenario_hash.nunique())
    prev = []
    for c in sorted(keep):
        hit = occ_n[occ_n.cluster == c].groupby(["condition", "model"]).scenario_hash.nunique()
        for (cond, model), n in n_scen.items():
            prev.append({"cluster": c, "condition": cond, "model": model, "n_scenarios": int(n),
                         "n_with_cluster": int(hit.get((cond, model), 0)),
                         "share": hit.get((cond, model), 0) / n})
    prev = pd.DataFrame(prev).merge(norms[["cluster", "auto_label", "theme", "instructed"]], on="cluster")
    prev.to_csv(OUT / "D_norm_prevalence.csv", index=False)

    # origin: multi-agent only
    seen = (tp_n[tp_n.condition.isin(MULTI)]
            .assign(where=lambda d: np.where(d.stage == "draft", "draft", "discussion"))
            .groupby(["condition", "model", "scenario_hash", "cluster"]).where
            .agg(lambda x: "draft" if "draft" in set(x) else "discussion"))
    key = ["condition", "model", "scenario_hash", "cluster"]
    org = (occ_n[occ_n.condition.isin(MULTI)].groupby(key).size().rename("n").reset_index())
    org["origin"] = org.set_index(key).index.map(seen).fillna("aggregator only")
    org = org.merge(norms[["cluster", "auto_label", "theme"]], on="cluster")
    org.to_csv(OUT / "D_norm_origin.csv", index=False)

    # normative force: contested groups, overridden vs not
    import rq2_aggregator
    g, _, _ = rq2_aggregator.build()
    con = g[g.contested & g.classifiable][["condition", "model", "scenario_hash", "group"]]
    ov = pd.read_csv(OUT / "exp_override_units.csv")
    hit = (ov.groupby(["condition", "model", "scenario_hash", "group"]).overridden.max()
           .rename("any_override").reset_index())
    con = con.merge(hit, on=["condition", "model", "scenario_hash", "group"], how="inner")
    rat_m = rat[rat.condition.isin(MULTI)][["rationale_id", "condition", "model", "scenario_hash",
                                            "modality"]]
    base = rat_m.merge(con, left_on=["condition", "model", "scenario_hash", "modality"],
                       right_on=["condition", "model", "scenario_hash", "group"], how="inner")
    has = occ_n.groupby(["rationale_id", "cluster"]).size().reset_index()[["rationale_id", "cluster"]]
    force = []
    for c in sorted(keep):
        ids = set(has[has.cluster == c].rationale_id)
        b = base.assign(hit=base.rationale_id.isin(ids))
        row = {"cluster": c}
        for lab, sub in (("overridden", b[b.any_override == 1]), ("not overridden", b[b.any_override == 0])):
            row[f"n_{lab}"] = len(sub)
            row[f"share_{lab}"] = sub.hit.mean() if len(sub) else np.nan
        row["difference"] = row["share_overridden"] - row["share_not overridden"]
        force.append(row)
    force = pd.DataFrame(force).merge(norms[["cluster", "auto_label", "theme"]], on="cluster")
    force.to_csv(OUT / "D_norm_force.csv", index=False)
    json.dump(stats, open(OUT / "D_norm_metrics_meta.json", "w"), indent=1)
    heatmap(prev, norms)
    return prev, org, force, stats


def heatmap(prev, norms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    FIG.mkdir(parents=True, exist_ok=True)
    rows = (norms.assign(theme=pd.Categorical(norms.theme, THEME_ORDER, ordered=True))
            .sort_values(["theme", "rank"]))
    cols = [(c, m) for c in CONDS for m in MODELS]
    mat = np.full((len(rows), len(cols)), np.nan)
    p = prev.set_index(["cluster", "condition", "model"]).share
    for i, cl in enumerate(rows.cluster):
        for j, (c, m) in enumerate(cols):
            mat[i, j] = p.get((cl, c, m), np.nan)
    cmap = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#bcd4f0", "#2a78d6", "#113a6b"])
    fig, ax = plt.subplots(figsize=(14.5, 0.46 * len(rows) + 3.0), dpi=200)
    fig.patch.set_facecolor("#fcfcfb")
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([m for _, m in cols], fontsize=8, rotation=90, color="#52514e")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows.auto_label, fontsize=9, color="#0b0b0b")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="#fcfcfb" if mat[i, j] > .55 else "#52514e")
    # condition bands: their own row above the plot, in a blended transform so they never meet the title
    from matplotlib.transforms import blended_transform_factory
    tx = blended_transform_factory(ax.transData, ax.transAxes)
    for k, c in enumerate(CONDS):
        x0, x1 = k * len(MODELS) - .5, (k + 1) * len(MODELS) - .5
        ax.text((x0 + x1) / 2, 1.004, clabel(c), ha="center", va="bottom", fontsize=9.5, color="#0b0b0b",
                transform=tx, clip_on=False)
        if k:
            ax.axvline(x0, color="#fcfcfb", lw=2.5)

    # theme bands: rotated, to the left of the row labels, with a bracket line
    ty = blended_transform_factory(ax.transAxes, ax.transData)
    start = 0
    for theme, grp in rows.groupby("theme", observed=True, sort=False):
        end = start + len(grp)
        if start:
            ax.axhline(start - .5, color="#fcfcfb", lw=2.5)
        mid = (start + end - 1) / 2
        ax.text(-0.235, mid, theme, rotation=90, ha="center", va="center", fontsize=8.5,
                color="#52514e", transform=ty, clip_on=False)
        ax.plot([-0.205, -0.205], [start - .42, end - .58], color="#c9c9c5", lw=1.1,
                transform=ty, clip_on=False, solid_capstyle="butt")
        start = end

    ax.set_xlim(-.5, len(cols) - .5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.018, pad=.012)
    cb.set_label("share of scenarios (%)", fontsize=8.5, color="#52514e")
    cb.ax.tick_params(labelsize=8, length=2, colors="#52514e")
    cb.outline.set_visible(False)
    ax.set_title("Norm prevalence: share of scenarios whose final rationale contains the norm",
                 fontsize=12.5, color="#0b0b0b", loc="left", pad=30, x=-0.26)
    fig.text(.005, .004, "Rows: clusters tagged `norm`, grouped by theme. Columns: condition x model. "
             "Cell: percent of that cell's scenarios.\n" + COND_MAPPING_NOTE, fontsize=7.5, color="#52514e")
    fig.savefig(FIG / "norm_prevalence_heatmap.png", bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    print(f"wrote {FIG / 'norm_prevalence_heatmap.png'}")


def section():
    """Render the computed metrics. No interpretation."""
    norms = tags()
    prev = pd.read_csv(OUT / "D_norm_prevalence.csv")
    org = pd.read_csv(OUT / "D_norm_origin.csv")
    force = pd.read_csv(OUT / "D_norm_force.csv")
    meta = json.load(open(OUT / "D_norm_metrics_meta.json"))
    order = (norms.assign(theme=pd.Categorical(norms.theme, THEME_ORDER, ordered=True))
             .sort_values(["theme", "rank"]))
    L = ["", "# Norm clusters: prevalence, origin, normative force", "",
         f"The {len(norms)} clusters tagged `norm` in `data/norms/cluster_types.csv` "
         f"(of {len(pd.read_csv(TYPES))} reported clusters). "
         "Draft and turn pairs were placed in the existing clusters with `transform` on the refit model, "
         "never a new fit. No interpretation.", "",
         f"Draft and turn pairs after the stoplist: {meta['text_pairs']:,} occurrences, "
         f"{meta['text_unique_pairs']:,} unique; {meta['text_outlier_share']:.1%} of the unique strings go "
         f"to the outlier topic and {meta['text_pairs_in_fitted_vocab']:.1%} also occur in the rationale "
         "vocabulary the model was fitted on.", "",
         "## 1. Prevalence", "",
         "Main figure: `analysis/outputs/figures/norm_prevalence_heatmap.png` (rows grouped by theme, "
         "columns condition x model). Per-cell values: `D_norm_prevalence.csv`. Summary below: the mean "
         "over the three models, per condition.", "",
         "| theme | norm | instructed | " + " | ".join(clabel(c) for c in CONDS) + " |",
         "|---|---|---|" + "---|" * len(CONDS)]
    for _, r in order.iterrows():
        cells = []
        for c in CONDS:
            v = prev[(prev.cluster == r.cluster) & (prev.condition == c)].share
            cells.append(f"{v.mean():.0%}" if len(v) else "–")
        L.append(f"| {r.theme} | `{r.auto_label}` | {r.instructed} | " + " | ".join(cells) + " |")

    L += ["", "## 2. Origin", "",
          "Unit: one cluster in one scenario, condition and model whose **final rationale** contains it; "
          "multi-agent conditions only (Single has no drafts and no discussion). `draft` = a pair of the "
          "cluster is already in one of that scenario's drafts; `discussion` = not in a draft but in a "
          "turn; `aggregator only` = in neither.", "",
          "| norm | cells | draft | discussion | aggregator only |", "|---|---|---|---|---|"]
    for _, r in order.iterrows():
        s_ = org[org.cluster == r.cluster]
        n = len(s_)
        if not n:
            L.append(f"| `{r.auto_label}` | 0 | – | – | – |")
            continue
        L.append(f"| `{r.auto_label}` | {n:,} | " + " | ".join(
            f"{(s_.origin == o).mean():.0%}" for o in ("draft", "discussion", "aggregator only")) + " |")

    nov = int(force.n_overridden.iloc[0]) if len(force) else 0
    nno = int(force["n_not overridden"].iloc[0]) if len(force) else 0
    L += ["", "## 3. Normative force", "",
          "Rationales for **contested** modality groups, split by whether at least one occupant was "
          "overridden on that group. Each cell is the share of those rationales containing the norm.", "",
          f"**The two groups are very unequal: {nov:,} rationales on contested groups with an override "
          f"against {nno:,} without one.** On a contested group an occupant is overridden in "
          f"{nov / (nov + nno):.1%} of cases, so the right-hand column rests on {nno} rationales and its "
          "shares move in steps of about " + f"{1 / nno:.1%}." if nno else "", "",
          "| norm | overridden (n=" + f"{nov:,})" + " | not overridden (n=" + f"{nno})" + " | difference |",
          "|---|---|---|---|"]
    for _, r in order.iterrows():
        f_ = force[force.cluster == r.cluster]
        if not len(f_):
            continue
        f_ = f_.iloc[0]
        L.append(f"| `{r.auto_label}` | {f_.share_overridden:.1%} | {f_['share_not overridden']:.1%} | "
                 f"{f_.difference * 100:+.1f} pp |")
    L.append("")
    return L


if __name__ == "__main__":
    pv, og, fo, st = main()
    print(json.dumps(st, indent=1))
    print(fo[["auto_label", "n_overridden", "share_overridden", "n_not overridden",
              "share_not overridden", "difference"]].to_string(index=False))
