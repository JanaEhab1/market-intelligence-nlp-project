"""Topic modelling with BERTopic (the Transformer for topics). Owner: Habiba.

How it works:
  1. A sentence Transformer (all-MiniLM-L6-v2) turns every review_text into
     a 384-number vector.
  2. BERTopic squeezes the vectors with UMAP, groups similar reviews with
     HDBSCAN and describes each group (topic) by its most typical words
     (class-based TF-IDF). Reviews that fit no group get topic -1 (outliers).
  3. Each topic is matched to one aspect from ASPECT_LABELS: the topic and a
     short description of every aspect are embedded with the same
     Transformer, and the closest aspect wins if it is close enough;
     otherwise the topic is "other". So no topic is labelled by hand.

Evaluation (CONTRACT.md section 3a): the 250 hand labels in
data/sample/aspects_labeled.csv are split (seed 42) into 50 dev and 200 test
reviews. The dev reviews choose the matching settings (topic words or
topic centre, similarity threshold, what to do with outliers); the 200 test
reviews are only used once, by mi.common.evaluation.evaluate().

Output: results/topics.csv      -> columns in RESULT_FILES["topics"]
        results/topic_info.csv  -> columns in RESULT_FILES["topic_info"]
        results/metrics_topics_bertopic.json, reports/figures/cm_topics_bertopic.png
        results/topics_bertopic_settings.json (settings chosen on the dev reviews)
        reports/figures/topics_aspect_sizes.png
        models/topics_embeddings_<name>.npy (cache, git-ignored)
Run   : python -m mi.topics.model --sample   (999 reviews of sample.csv, minutes on a CPU)
        python -m mi.topics.model            (all 146,675 reviews: use a Colab GPU,
                                              see notebooks/topics_colab.ipynb)
topic_label holds the matched aspect, so the dashboard and the competitor
analysis can group by aspect; topic_info.csv keeps each topic's top words.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from mi.common import RESULT_FILES, load_config, path
from mi.common.schemas import ASPECT_LABELS

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
N_DEV = 50
OUTLIER_TOPIC = -1

# What each aspect is about, in review-like words. These sentences (not the
# hand labels) are what topics are matched against.
ASPECT_DESCRIPTIONS = {
    "battery": "battery life, battery drains fast, charging, charger, holds a charge",
    "camera": "camera, photos, pictures, video quality, front and back camera",
    "screen": "screen, display, touch screen, screen size, brightness, resolution",
    "price": "price, cheap, expensive, value for money, worth the money, good deal",
    "performance": "speed, slow, lag, freezes, apps, software, android update, memory, storage",
    "delivery_seller": "shipping, delivery, packaging, seller, refurbished, used condition, scratches on arrival",
    "durability": "stopped working, broke, defective, died after a few months, build quality",
}

# Words in almost every review say nothing about its topic.
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | {"phone", "phones", "cell", "cellphone"})

# Settings tried on the dev reviews.
SOURCES = ["words", "centroid"]
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.10, 0.61, 0.05)]
OUTLIER_MODES = ["other", "nearest"]


# ---------------------------------------------------------------- embeddings
def get_encoder(name: str = EMBEDDING_MODEL):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed(texts, encoder, batch_size: int = 64) -> np.ndarray:
    """Unit-length sentence vectors, so a dot product is the cosine similarity."""
    return encoder.encode(list(texts), batch_size=batch_size, show_progress_bar=len(texts) > 2000,
                          normalize_embeddings=True)


def cached_embeddings(texts, encoder, cache_name: str) -> np.ndarray:
    """Embed once and keep the vectors in models/ (git-ignored); recomputed if the size changes."""
    cache = path("models_dir") / f"topics_embeddings_{cache_name}.npy"
    if cache.exists():
        vectors = np.load(cache)
        if len(vectors) == len(texts):
            print(f"using cached embeddings {cache}")
            return vectors
    vectors = embed(texts, encoder)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, vectors)
    return vectors


# -------------------------------------------------------------------- BERTopic
def fit_topics(texts, embeddings: np.ndarray, min_topic_size: int = 50, n_topics: int | None = None,
               seed: int | None = None):
    """Fit BERTopic on precomputed embeddings. Returns (topic_model, topic id per review)."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    seed = load_config()["split"]["random_seed"] if seed is None else seed
    n_docs = len(texts)
    umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed)
    # "leaf" keeps many small, specific topics; the default ("eom") tends to
    # merge most short reviews into one giant topic.
    hdbscan_model = HDBSCAN(min_cluster_size=min_topic_size, min_samples=5, metric="euclidean",
                            cluster_selection_method="leaf", prediction_data=True)
    # Topic words: ignore English stop words and words in fewer than ~0.05% of reviews.
    vectorizer = CountVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2),
                                 min_df=max(2, n_docs // 2000))
    model = BERTopic(umap_model=umap_model, hdbscan_model=hdbscan_model, vectorizer_model=vectorizer,
                     nr_topics=n_topics, top_n_words=10, calculate_probabilities=False, verbose=True)
    topics, _ = model.fit_transform(list(texts), embeddings)
    return model, np.asarray(topics)


def topic_words(topic_model) -> dict[int, list[str]]:
    """Top words of every topic (outliers included), from BERTopic's c-TF-IDF."""
    return {int(t): [w for w, _ in words] for t, words in topic_model.get_topics().items()}


def topic_centroids(topics: np.ndarray, embeddings: np.ndarray) -> dict[int, np.ndarray]:
    """Mean review vector of each topic, scaled to unit length."""
    out = {}
    for t in np.unique(topics):
        c = embeddings[topics == t].mean(axis=0)
        out[int(t)] = c / (np.linalg.norm(c) or 1.0)
    return out


# ---------------------------------------------------------- topic -> aspect
def aspect_similarity(topic_vectors: dict[int, np.ndarray], aspect_vectors: np.ndarray) -> dict[int, np.ndarray]:
    """Cosine similarity of every topic to every aspect description (unit vectors)."""
    return {t: aspect_vectors @ v for t, v in topic_vectors.items()}


def label_topics(similarity: dict[int, np.ndarray], threshold: float,
                 aspects: list[str] | None = None) -> dict[int, str]:
    """Closest aspect for each topic, or "other" when no aspect is similar enough."""
    aspects = list(ASPECT_DESCRIPTIONS) if aspects is None else aspects
    labels = {}
    for t, sims in similarity.items():
        best = int(np.argmax(sims))
        labels[t] = aspects[best] if sims[best] >= threshold else "other"
    labels[OUTLIER_TOPIC] = "other"  # the outlier "topic" is not a real topic
    return labels


def nearest_topics(embeddings: np.ndarray, centroids: dict[int, np.ndarray]) -> np.ndarray:
    """Closest real topic (by centroid) for each vector: used to place outliers."""
    ids = [t for t in centroids if t != OUTLIER_TOPIC]
    matrix = np.stack([centroids[t] for t in ids])
    return np.asarray(ids)[np.argmax(embeddings @ matrix.T, axis=1)]


def assign_topics(topics: np.ndarray, embeddings: np.ndarray, centroids: dict[int, np.ndarray],
                  outlier_mode: str) -> np.ndarray:
    """Keep outliers as -1 ("other") or move each one to its nearest topic."""
    topics = np.asarray(topics).copy()
    mask = topics == OUTLIER_TOPIC
    if outlier_mode == "nearest" and mask.any() and len(centroids) > 1:
        topics[mask] = nearest_topics(embeddings[mask], centroids)
    return topics


# ------------------------------------------------------------- evaluation
def load_hand_labels() -> pd.DataFrame:
    """The 250 hand-labelled reviews: review_id, aspect."""
    labeled = pd.read_csv(path("sample_file").parent / "aspects_labeled.csv")
    bad = set(labeled["aspect"]) - set(ASPECT_LABELS)
    if bad:
        raise ValueError(f"unknown aspects in aspects_labeled.csv: {bad}")
    return labeled


def dev_test_split(labeled: pd.DataFrame, n_dev: int = N_DEV, seed: int | None = None):
    """Seeded split of the hand labels: n_dev reviews to choose settings, the rest to test."""
    seed = load_config()["split"]["random_seed"] if seed is None else seed
    return train_test_split(labeled, train_size=n_dev, random_state=seed)


def predict_aspects(topics: np.ndarray, embeddings: np.ndarray, centroids, similarities,
                    settings: dict) -> tuple[np.ndarray, dict[int, str]]:
    """Aspect per review for one combination of settings."""
    final = assign_topics(topics, embeddings, centroids, settings["outlier_mode"])
    mapping = label_topics(similarities[settings["source"]], settings["threshold"])
    return np.array([mapping[int(t)] for t in final]), mapping


def tune(dev_rows: np.ndarray, dev_true, topics, embeddings, centroids, similarities) -> dict:
    """Try every source x threshold x outlier mode on the dev reviews; keep the best macro-F1."""
    best = None
    for source in SOURCES:
        for outlier_mode in OUTLIER_MODES:
            for threshold in THRESHOLDS:
                settings = {"source": source, "threshold": threshold, "outlier_mode": outlier_mode}
                pred, _ = predict_aspects(topics[dev_rows], embeddings[dev_rows], centroids,
                                          similarities, settings)
                f1 = f1_score(dev_true, pred, labels=ASPECT_LABELS, average="macro", zero_division=0)
                if best is None or f1 > best["dev_macro_f1"]:
                    best = {**settings, "dev_macro_f1": round(float(f1), 4)}
    return best


# ------------------------------------------------------------------ outputs
def write_outputs(review_ids, topics, mapping, topic_model, aspects_per_review) -> None:
    results = path("results_dir")
    results.mkdir(parents=True, exist_ok=True)

    name, cols = RESULT_FILES["topics"]
    pd.DataFrame({"review_id": review_ids, "topic_id": topics,
                  "topic_label": aspects_per_review})[cols].to_csv(results / name, index=False)

    words = topic_words(topic_model)
    sizes = pd.Series(topics).value_counts()
    info = pd.DataFrame({
        "topic_id": sorted(sizes.index),
        "topic_label": [mapping[int(t)] for t in sorted(sizes.index)],
        "top_words": [", ".join(words.get(int(t), [])[:8]) for t in sorted(sizes.index)],
        "size": [int(sizes[t]) for t in sorted(sizes.index)],
    })
    name, cols = RESULT_FILES["topic_info"]
    info[cols].to_csv(results / name, index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = pd.Series(aspects_per_review).value_counts().reindex(ASPECT_LABELS, fill_value=0)
    figs = path("figures_dir")
    figs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    counts.plot.barh(ax=ax, color="#4C72B0")
    ax.invert_yaxis()
    ax.set_xlabel("reviews")
    ax.set_title("Reviews per aspect (BERTopic topics matched to aspects)")
    fig.tight_layout()
    fig.savefig(figs / "topics_aspect_sizes.png", dpi=150)
    plt.close(fig)


def main() -> None:
    from mi.common.evaluation import evaluate

    parser = argparse.ArgumentParser(description="BERTopic topics + aspects")
    parser.add_argument("--sample", action="store_true", help="use the 999 reviews of sample.csv (fast check)")
    parser.add_argument("--min-topic-size", type=int, default=None,
                        help="smallest topic (default 50 on all reviews, 10 on --sample)")
    parser.add_argument("--n-topics", type=int, default=None, help="merge down to this many topics")
    args = parser.parse_args()

    if args.sample:
        reviews = pd.read_csv(path("sample_file"))
        cache_name, min_size = "sample", args.min_topic_size or 10
    else:
        reviews = pd.read_csv(path("processed_dir") / "clean.csv")
        cache_name, min_size = "clean", args.min_topic_size or 50
    reviews = reviews.dropna(subset=["review_text"]).reset_index(drop=True)
    texts = reviews["review_text"].astype(str).tolist()
    print(f"{len(texts)} reviews, min_topic_size={min_size}")

    encoder = get_encoder()
    embeddings = cached_embeddings(texts, encoder, cache_name)
    topic_model, topics = fit_topics(texts, embeddings, min_topic_size=min_size, n_topics=args.n_topics)
    n_real = len(set(topics) - {OUTLIER_TOPIC})
    print(f"{n_real} topics, {np.mean(topics == OUTLIER_TOPIC):.1%} of reviews are outliers")

    # Topic -> aspect similarities, two ways: from the topic's words or its centre.
    aspect_vecs = embed(list(ASPECT_DESCRIPTIONS.values()), encoder)
    centroids = topic_centroids(topics, embeddings)
    words = topic_words(topic_model)
    real = [t for t in words if t != OUTLIER_TOPIC]
    word_vecs = dict(zip(real, embed([" ".join(words[t]) for t in real], encoder)))
    similarities = {
        "words": aspect_similarity(word_vecs, aspect_vecs),
        "centroid": aspect_similarity({t: c for t, c in centroids.items() if t != OUTLIER_TOPIC}, aspect_vecs),
    }

    # Hand labels: tune on 50 dev, evaluate once on 200 test.
    labeled = load_hand_labels()
    row_of = pd.Series(reviews.index, index=reviews["review_id"])
    missing = set(labeled["review_id"]) - set(row_of.index)
    if missing:
        raise ValueError(f"{len(missing)} labelled reviews are not in the fitted data, e.g. {sorted(missing)[:5]}")
    dev, test = dev_test_split(labeled)
    dev_rows, test_rows = row_of[dev["review_id"]].to_numpy(), row_of[test["review_id"]].to_numpy()

    best = tune(dev_rows, dev["aspect"], topics, embeddings, centroids, similarities)
    print(f"chosen on {len(dev)} dev reviews: {best}")
    aspects, mapping = predict_aspects(topics, embeddings, centroids, similarities, best)
    final_topics = assign_topics(topics, embeddings, centroids, best["outlier_mode"])

    metrics = evaluate(test["aspect"].tolist(), aspects[test_rows].tolist(), labels=ASPECT_LABELS,
                       module="topics", model="bertopic")
    print(f"test ({len(test)} reviews): accuracy={metrics['accuracy']:.3f} macro-F1={metrics['macro_f1']:.3f}")

    settings = {**best, "embedding_model": EMBEDDING_MODEL, "data": "sample" if args.sample else "clean",
                "n_reviews": len(texts), "min_topic_size": min_size, "n_topics": n_real,
                "outlier_share": round(float(np.mean(topics == OUTLIER_TOPIC)), 4),
                "n_dev": len(dev), "n_test": len(test)}
    with open(path("results_dir") / "topics_bertopic_settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)

    write_outputs(reviews["review_id"].to_numpy(), final_topics, mapping, topic_model, aspects)
    print("wrote results/topics.csv, results/topic_info.csv and the metrics")


if __name__ == "__main__":
    main()
