"""Norm clustering with the object stoplist, automatic labels
the pair-to-cluster map, and the figures.

Re-runs the clustering of norm_clusters.py with the same embedder, UMAP and BERTopic settings and the same
seed, after dropping every pair whose object lemma is on the stoplist. Cluster ids are new and do not
correspond to the pre-stoplist run.

  python analysis/descriptive/norm_clusters_label.py
"""
import json
import random
from collections import Counter

import numpy as np
import pandas as pd

from loader import OUT, load
from norm_clusters import (EMBEDDER, N_EXAMPLES, SEED, SPACY_MODEL, TOP_N, rationales,
                           verb_object_pairs)

FIG = OUT.parents[0] / "figures"

# Stoplist. Two categories, applied to every token on the object side (compound modifiers and
# head), never to the verb.
STOP_MODALITY = {  # (a) modality terms, their synonyms, and their parts or locations
    "light", "lights", "lighting", "lamp", "display", "displays", "screen", "screens", "music", "song",
    "playlist", "podcast", "audio", "volume", "sound", "ac", "air", "airflow", "fan", "climate", "heater",
    "window", "windows", "seat", "seats", "mirror", "mirrors", "shade", "shades", "scent", "fragrance",
    "cabin", "setting", "settings", "recline", "assistant", "voice", "footwell", "footwells", "dashboard",
    "door", "doors", "panel", "panels",
}
STOP_GENERIC = {  # (b) pronouns and generic nouns
    "it", "them", "they", "their", "this", "that", "these", "those", "other", "others", "one",
    "everything", "option",
}
STOPLIST = STOP_MODALITY | STOP_GENERIC


def obj(pair):
    """The object head of a verb-object pair: its last token."""
    return pair.rsplit(" ", 1)[-1]


def object_tokens(pair):
    """Every token on the object side: the compound modifiers and the head."""
    return pair.split()[1:]


def stopped(pair):
    return any(t in STOPLIST for t in object_tokens(pair))


def auto_label(counts, rationales=None):
    """Label = the cluster's most frequent verb-object pair. Ties by the number of
    rationales containing the pair, then alphabetically. Also returns the most frequent object alone."""
    if not counts:
        return "", ""
    rationales = rationales or {}
    best = sorted(counts.items(), key=lambda kv: (-kv[1], -rationales.get(kv[0], 0), kv[0]))[0][0]
    objs = Counter()
    for p, n in counts.items():
        objs[obj(p)] += n
    top_obj = sorted(objs.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return best, top_obj


def main():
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
    # --- stoplist, applied before the fit
    n_pairs_before, n_rat_before = len(occ), occ.rationale_id.nunique()
    occ["object"] = occ.pair.map(obj)
    stop = occ.pair.map(stopped)
    dropped, occ = occ[stop], occ[~stop]
    drop_stats = {
        "pair_occurrences_before": n_pairs_before, "pair_occurrences_dropped": len(dropped),
        "pair_occurrences_after": len(occ),
        "unique_pairs_before": int(dropped.pair.nunique() + occ.pair.nunique()),
        "unique_pairs_dropped": int(dropped.pair.nunique()), "unique_pairs_after": int(occ.pair.nunique()),
        "rationales_with_a_pair_before": int(n_rat_before),
        "rationales_with_a_pair_after": int(occ.rationale_id.nunique()),
        "rationales_emptied_by_the_stoplist": int(n_rat_before - occ.rationale_id.nunique()),
        "rationales_total": int(len(rat)),
        "top_dropped_objects": dropped.object.value_counts().head(15).to_dict(),
        "dropped_on_a_compound_modifier_only": int((~dropped.object.isin(STOPLIST)).sum()),
        "stoplist_terms_never_seen": sorted(
            STOPLIST - {t for p in dropped.pair.unique() for t in object_tokens(p)}),
    }
    (OUT / "D_stoplist_report.json").write_text(json.dumps(drop_stats, indent=1))

    uniq = sorted(occ.pair.unique())
    emb_model = SentenceTransformer(EMBEDDER)
    uemb = emb_model.encode(uniq, batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    umap5 = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
    topics, _ = BERTopic(embedding_model=emb_model, umap_model=umap5, min_topic_size=10,
                         calculate_probabilities=False).fit_transform(uniq, uemb)
    pair_cluster = dict(zip(uniq, topics))
    occ["cluster"] = occ.pair.map(pair_cluster)

    sizes = occ.cluster.value_counts()
    top = [t for t in sizes.index if t != -1][:TOP_N]

    pd.DataFrame({"pair": uniq, "cluster": topics}).to_csv(OUT / "D_pair_clusters.csv", index=False)
    rows = []
    for rank, t in enumerate(top, 1):
        sub_t = occ[occ.cluster == t]
        counts = sub_t.pair.value_counts().to_dict()
        rat_n = sub_t.groupby("pair").rationale_id.nunique().to_dict()
        lab, top_obj = auto_label(counts, rat_n)
        rows.append({"rank": rank, "cluster": int(t), "auto_label": lab, "top_object": top_obj,
                     "n_pair_occurrences": int(sizes[t]), "n_unique_pairs": len(counts)})
    labels = pd.DataFrame(rows)
    labels.to_csv(OUT / "D_cluster_labels.csv", index=False)

    # cluster descriptions for the tagging page: top pairs and 5 example rationales (fixed seed).
    # Prevalence is deliberately not recomputed here.
    rng = random.Random(SEED)
    desc, examples = [], []
    for rank, t in enumerate(top, 1):
        sub = occ[occ.cluster == t]
        common = sub.pair.value_counts().head(10)
        desc.append({"rank": rank, "cluster": int(t), "n_pair_occurrences": len(sub),
                     "n_unique_pairs": sub.pair.nunique(), "n_rationales": sub.rationale_id.nunique(),
                     "top_pairs": "; ".join(f"{q} ({n})" for q, n in common.items())})
        ids = sorted(sub.rationale_id.unique())
        for rid in rng.sample(ids, min(N_EXAMPLES, len(ids))):
            examples.append({"rank": rank, "cluster": int(t), "rationale": rat.loc[rid].rationale,
                             "pairs_in_cluster": "; ".join(sorted(set(sub[sub.rationale_id == rid].pair)))})
    pd.DataFrame(desc).to_csv(OUT / "D_top_clusters.csv", index=False)
    pd.DataFrame(examples).to_csv(OUT / "D_cluster_examples.csv", index=False)
    stale = OUT / "D_cluster_prevalence.csv"
    if stale.exists():
        stale.rename(OUT / "D_cluster_prevalence_prestoplist.csv")

    # 2D projection for the figure only
    xy = UMAP(n_neighbors=15, n_components=2, min_dist=0.0, metric="cosine",
              random_state=SEED).fit_transform(uemb)
    coords = pd.DataFrame({"pair": uniq, "cluster": topics, "x": xy[:, 0], "y": xy[:, 1]})
    coords["n_occurrences"] = coords.pair.map(occ.pair.value_counts())
    coords.to_csv(OUT / "D_umap2d.csv", index=False)
    figure(coords, labels)
    print(labels.to_string(index=False))
    drop_stats["outlier_share_of_unique_pairs"] = float(np.mean(np.array(topics) == -1))
    (OUT / "D_stoplist_report.json").write_text(json.dumps(drop_stats, indent=1))
    print(json.dumps(drop_stats, indent=1))


# Palette: reference instance of the dataviz skill, validated with its validate_palette.js
# (light surface #fcfcfb). Identity is carried by the direct labels, never by hue: 20 clusters is far
# past the 8-slot categorical limit, so one accent is used and the clusters are named, not coloured.
ACCENT, GREY, SURFACE = "#2a78d6", "#d4d4d1", "#fcfcfb"
INK, INK_2 = "#0b0b0b", "#52514e"


def _declutter(xs, ys, texts, gap, xspan, lo, hi, rounds=200):
    """Nudge labels apart vertically so boxes do not overlap; x stays put. The horizontal test uses an
    estimate of each box's width from its text length, so long labels push apart sooner."""
    ys = list(ys)
    half = [xspan * (0.018 + 0.0085 * len(t)) for t in texts]
    for _ in range(rounds):
        moved = False
        order = sorted(range(len(ys)), key=lambda i: ys[i])
        for ai in range(len(order)):
            for bi in range(ai + 1, len(order)):
                a, b = order[ai], order[bi]
                if ys[b] - ys[a] >= gap:
                    break
                if abs(xs[a] - xs[b]) < half[a] + half[b]:
                    shift = (gap - (ys[b] - ys[a])) / 2 + 1e-6
                    ys[a] -= shift
                    ys[b] += shift
                    moved = True
        ys = [min(max(y, lo), hi) for y in ys]
        if not moved:
            break
    return ys


def figure(coords, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    top = labels.cluster.tolist()
    rest = coords[~coords.cluster.isin(top)]

    # --- main figure: one accent, identity by direct label
    fig, ax = plt.subplots(figsize=(9.5, 7.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.scatter(rest.x, rest.y, s=1.6, c=GREY, linewidths=0, alpha=.55, zorder=1)
    shown = coords[coords.cluster.isin(top)]
    ax.scatter(shown.x, shown.y, s=16, c=ACCENT, linewidths=.4, edgecolors=SURFACE, alpha=.95, zorder=2)
    cen = (shown.groupby("cluster")[["x", "y"]].median()
           .reindex(top).reset_index().merge(labels, on="cluster"))
    span = coords.y.max() - coords.y.min()
    off = span * .035  # lift the box off its own points, so the cluster stays visible
    ys = _declutter(cen.x.tolist(), [y + off for y in cen.y], cen.auto_label.tolist(),
                    span * .05, coords.x.max() - coords.x.min(),
                    coords.y.min(), coords.y.max() + off)
    for (_, r), ly in zip(cen.iterrows(), ys):
        ax.annotate(r.auto_label, xy=(r.x, r.y), xytext=(r.x, ly), fontsize=8.5, color=INK,
                    ha="center", va="center", zorder=3,
                    bbox=dict(boxstyle="round,pad=0.22", fc=SURFACE, ec="#b9b9b5", lw=.6, alpha=.95),
                    arrowprops=dict(arrowstyle="-", color="#9a9a96", lw=.6, shrinkA=2, shrinkB=5))
    ax.set_xlabel("UMAP 1", fontsize=9, color=INK_2)
    ax.set_ylabel("UMAP 2", fontsize=9, color=INK_2)
    ax.set_title("Verb–object pairs in aggregator rationales", fontsize=12, color=INK, loc="left",
                 pad=24)
    ax.text(0, 1.012, f"{len(coords):,} unique pairs after the object stoplist; the {len(top)} largest clusters in "
            "blue, each named by its most frequent verb–object pair", transform=ax.transAxes, fontsize=8.5, color=INK_2,
            va="bottom")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c9c9c5")
    ax.tick_params(labelsize=8, colors=INK_2, length=3)
    fig.text(.01, .012, "Colour marks cluster membership only; the labels carry identity. 2D UMAP of the "
             "same embeddings, for display; the clustering used 5 components.", fontsize=7, color=INK_2)
    fig.tight_layout(rect=[0, .03, 1, 1])
    fig.savefig(FIG / "umap_clusters.png", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    # --- small multiples: one panel per cluster, since 20 identities cannot be carried by hue
    ncol, nrow = 5, 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 9), dpi=200, sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (_, r) in zip(axes.ravel(), labels.iterrows()):
        c = coords[coords.cluster == r.cluster]
        ax.set_facecolor(SURFACE)
        ax.scatter(coords.x, coords.y, s=.8, c=GREY, linewidths=0, alpha=.5)
        ax.scatter(c.x, c.y, s=5, c=ACCENT, linewidths=0, alpha=.95)
        ax.set_title(f"{r.auto_label}  ·  {r.n_pair_occurrences:,}", fontsize=8, color=INK, loc="left",
                     pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#dcdcd8")
    for ax in axes.ravel()[len(labels):]:
        ax.set_visible(False)
    fig.suptitle("Each of the 20 largest clusters, in the same projection", fontsize=12, color=INK, x=.01,
                 ha="left")
    fig.text(.01, .012, "Panel title: the cluster's most frequent verb–object pair and its number of "
             "pair occurrences. Grey: all unique pairs.", fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=[0, .025, 1, .975])
    fig.savefig(FIG / "umap_clusters_small_multiples.png", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {FIG / 'umap_clusters.png'} and umap_clusters_small_multiples.png")


def section():
    """Automatic labels and the figures; the norm-only metrics live in norm_metrics.py."""
    import pandas as pd
    t = pd.read_csv(OUT / "D_cluster_labels.csv")
    types = OUT.parents[1] / "data/norms/cluster_types.csv"
    L = ["", "# Norm clusters: automatic labels", "",
         "Label rule: the cluster's most frequent verb-object pair, after the object "
         "stoplist above. Cluster ids are from the post-stoplist refit (seed 42, settings "
         "unchanged) and do not correspond to the earlier run. No interpretation.", "",
         "Appendix figures: `analysis/outputs/figures/umap_clusters.png` and "
         "`umap_clusters_small_multiples.png`. The main norm figure is the prevalence heatmap "
         "(`norm_prevalence_heatmap.png`).", "",
         "| rank | cluster | auto label (most frequent pair) | most frequent object | pair occurrences | unique pairs |",
         "|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r['rank']} | {r.cluster} | `{r.auto_label}` | `{r.top_object}` | "
                 f"{r.n_pair_occurrences:,} | {r.n_unique_pairs} |")
    dup = t.auto_label[t.auto_label.duplicated(keep=False)].unique()
    if len(dup):
        L += ["", "Labels shared by more than one cluster: "
              + ", ".join(f"`{d}`" for d in dup) + ". The rule allows this; cluster id disambiguates."]
    L += ["", "Prevalence, origin, and normative force for the clusters tagged `norm` are produced by "
          "`analysis/descriptive/norm_metrics.py` and are "
          + ("included below." if types.exists() else
             "**not computed yet**: they need `data/norms/cluster_types.csv`, exported from "
             "`data/norms/label_clusters.html`."), ""]
    return L


if __name__ == "__main__":
    main()
