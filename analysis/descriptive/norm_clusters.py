"""D. Norm clusters (RQ4), prevalence only. Every aggregator rationale (one per modality in the final
setting; all conditions including C0, all models) is parsed with spaCy into verb-object pairs
(a verb and its direct object, the object with its compound modifiers, all lemmatized and lowercased).
One BERTopic model is fit on the unique pair strings pooled over conditions and models (fitting on
every occurrence splits identical strings across clusters), so cluster ids are shared; each occurrence
gets its string's cluster, and prevalence is reported per condition x model. Clusters are not labeled."""
import json
import random
from importlib import metadata

import numpy as np
import pandas as pd

from loader import OUT, load

SEED = 42
EMBEDDER = "all-MiniLM-L6-v2"
SPACY_MODEL = "en_core_web_sm"
TOP_N = 20
N_EXAMPLES = 5
OBJ_DEPS = ("dobj", "obj")


def rationales(calls):
    final = calls[calls.stage.isin(["aggregate", "single_agent"])]
    rows = []
    for _, c in final.iterrows():
        for mod, v in (c.settings or {}).items():
            text = (v or {}).get("rationale", "").strip()
            if text:
                rows.append({"condition": c.condition, "model": c.model_key, "scenario_hash": c.scenario_hash,
                             "modality": mod, "rationale": text})
    return pd.DataFrame(rows)


def verb_object_pairs(nlp, texts):
    out = []
    for doc in nlp.pipe(texts, batch_size=256):
        pairs = []
        for tok in doc:
            if tok.dep_ in OBJ_DEPS and tok.head.pos_ in ("VERB", "AUX"):
                comp = [c.lemma_.lower() for c in tok.children if c.dep_ == "compound"]
                pairs.append(" ".join([tok.head.lemma_.lower(), *comp, tok.lemma_.lower()]))
        out.append(pairs)
    return out


TEXT_CONDS = ["C1", "C2", "C2b", "C3", "S2-family", "S2-carpool"]


def text_pairs(nlp, calls):
    """Verb-object pairs of every draft and discussion turn (multi-agent conditions); input to norm_metrics.py."""
    c = calls[calls.stage.isin(["draft", "turn"]) & calls.condition.isin(TEXT_CONDS)]
    c = c[c.response_text.fillna("").str.strip() != ""]
    c = c.assign(pair=verb_object_pairs(nlp, c.response_text.tolist()))
    return (c[["condition", "model_key", "scenario_hash", "stage", "speaker", "pair"]]
            .rename(columns={"model_key": "model"}).explode("pair").dropna(subset=["pair"]))


def main():
    import bertopic, sentence_transformers, sklearn, spacy, umap
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from umap import UMAP

    random.seed(SEED)
    np.random.seed(SEED)
    nlp = spacy.load(SPACY_MODEL, disable=["ner"])
    versions = {"spacy": spacy.__version__, SPACY_MODEL: nlp.meta["version"], "bertopic": bertopic.__version__,
                "sentence_transformers": sentence_transformers.__version__, "embedder": EMBEDDER,
                "umap": metadata.version("umap-learn"),
                "hdbscan": metadata.version("hdbscan"), "scikit_learn": sklearn.__version__,
                "seed": SEED, "umap_params": {"n_neighbors": 15, "n_components": 5, "min_dist": 0.0,
                                              "metric": "cosine", "random_state": SEED},
                "bertopic_params": {"min_topic_size": 10, "fit_on": "unique pair strings"}}

    calls = load()
    rat = rationales(calls)
    rat["pairs"] = verb_object_pairs(nlp, rat.rationale.tolist())
    rat["rationale_id"] = range(len(rat))
    occ = rat[["rationale_id", "pairs"]].explode("pairs").dropna(subset=["pairs"]).rename(columns={"pairs": "pair"})

    uniq = sorted(occ.pair.unique())
    emb_model = SentenceTransformer(EMBEDDER)
    uemb = emb_model.encode(uniq, batch_size=256, show_progress_bar=False, normalize_embeddings=True)

    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
    topic_model = BERTopic(embedding_model=emb_model, umap_model=umap_model, min_topic_size=10,
                           calculate_probabilities=False)
    topics, _ = topic_model.fit_transform(uniq, uemb)
    occ["cluster"] = occ.pair.map(dict(zip(uniq, topics)))

    sizes = occ.cluster.value_counts()
    top = [t for t in sizes.index if t != -1][:TOP_N]

    # top clusters: size, top pair strings, 5 example rationales (fixed seed)
    rng = random.Random(SEED)
    clusters, examples = [], []
    for rank, t in enumerate(top, 1):
        sub = occ[occ.cluster == t]
        common = sub.pair.value_counts().head(10)
        clusters.append({"rank": rank, "cluster": t, "n_pair_occurrences": len(sub),
                         "n_unique_pairs": sub.pair.nunique(), "n_rationales": sub.rationale_id.nunique(),
                         "top_pairs": "; ".join(f"{p} ({n})" for p, n in common.items())})
        ids = sorted(sub.rationale_id.unique())
        for rid in rng.sample(ids, min(N_EXAMPLES, len(ids))):
            r = rat.loc[rid]
            examples.append({"rank": rank, "cluster": t, "rationale": r.rationale,
                             "pairs_in_cluster": "; ".join(sorted(set(sub[sub.rationale_id == rid].pair)))})
    pd.DataFrame(clusters).to_csv(OUT / "D_top_clusters.csv", index=False)
    pd.DataFrame(examples).to_csv(OUT / "D_cluster_examples.csv", index=False)

    # prevalence: share of scenarios (per condition x model) with any rationale in the cluster
    occ = occ.merge(rat[["rationale_id", "condition", "model", "scenario_hash"]], on="rationale_id")
    n_scen = calls[calls.stage.isin(["aggregate", "single_agent"])].groupby(["condition", "model_key"]).scenario_hash.nunique()
    prev = []
    for t in top:
        hit = occ[occ.cluster == t].groupby(["condition", "model"]).scenario_hash.nunique()
        for (cond, model), n in n_scen.items():
            k = int(hit.get((cond, model), 0))
            prev.append({"rank": top.index(t) + 1, "cluster": t, "condition": cond, "model": model,
                         "n_scenarios": int(n), "n_with_cluster": k, "share": round(k / n, 4)})
    pd.DataFrame(prev).to_csv(OUT / "D_cluster_prevalence.csv", index=False)

    stats = {"n_rationales": len(rat), "n_rationales_without_pair": int((rat.pairs.map(len) == 0).sum()),
             "n_pair_occurrences": len(occ), "n_unique_pairs": len(uniq),
             "n_clusters_excl_outlier": int(sizes.drop(-1, errors="ignore").size),
             "outlier_share_of_pair_occurrences": round(float(sizes.get(-1, 0)) / len(occ), 4),
             "outlier_share_of_unique_pairs": round(float(np.mean(np.array(topics) == -1)), 4),
             "top_criterion": "number of pair occurrences assigned to the cluster (outlier topic -1 excluded)"}
    json.dump({"versions": versions, "stats": stats}, open(OUT / "D_meta.json", "w"), indent=1)
    rat.drop(columns=["rationale"]).assign(pairs=rat.pairs.map("; ".join)).to_csv(OUT / "D_rationale_pairs.csv", index=False)
    text_pairs(nlp, calls).to_csv(OUT / "D_text_pairs.csv", index=False)
    print(json.dumps({"versions": versions, "stats": stats}, indent=1))
    print(pd.DataFrame(clusters).to_string(index=False))


if __name__ == "__main__":
    main()
