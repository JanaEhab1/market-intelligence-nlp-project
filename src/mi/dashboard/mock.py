"""Mock result files so the dashboard can be built before the real ones exist. Owner: Nada.

Builds every hand-off file from CONTRACT.md section 3, in exactly the
RESULT_FILES formats, from the 999 reviews in data/sample/sample.csv, plus
fake metrics_*.json files. The values come from simple keyword rules and
random noise: they are NOT model results. Every file lands in results/mock/,
so it never mixes with real results, and every metrics file has "mock": true.

Run: python -m mi.dashboard.mock
"""
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from mi.common import RESULT_FILES, load_config, path
from mi.common.schemas import ASPECT_LABELS, INTENT_LABELS, SENTIMENT_LABELS

ASPECT_WORDS = {
    "battery": ["battery", "charge", "charging", "charger"],
    "camera": ["camera", "photo", "picture", "video"],
    "screen": ["screen", "display", "touch", "cracked"],
    "price": ["price", "money", "cheap", "worth", "value"],
    "performance": ["slow", "fast", "app", "apps", "freeze", "lag", "software", "memory"],
    "delivery_seller": ["seller", "shipping", "arrived", "package", "box", "refurbished", "used"],
    "durability": ["broke", "stopped", "died", "months", "weeks", "quality"],
}
STOPWORDS = set("""a an the and or but if to of in on for with at by from is are was were be been it its
this that these those i me my we you your he she they them phone phones not no very so too just
have has had do does did can will would could should all as about than then there when what
which who one also get got im ive dont its it's really only even after up out more much like""".split())


def mock_dir():
    return path("results_dir") / "mock"


def _noisy(true_labels, labels, accuracy, rng):
    """Copy of the true labels with (1 - accuracy) of them swapped for another label."""
    pred = np.array(true_labels, dtype=object)
    flip = rng.random(len(pred)) > accuracy
    for i in np.where(flip)[0]:
        pred[i] = rng.choice([label for label in labels if label != pred[i]])
    return list(pred)


def _metrics(y_true, y_pred, labels, module, model) -> dict:
    """Same keys as mi.common.evaluation.evaluate() writes, plus "mock": true."""
    return {
        "module": module, "model": model, "mock": True, "n_test": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def rule_aspect(text: str) -> str:
    words = re.findall(r"[a-z']+", str(text).lower())
    hits = {a: sum(words.count(w) for w in ws) for a, ws in ASPECT_WORDS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] > 0 else "other"


def rule_intent(text: str, sentiment: str) -> str:
    t = str(text).lower()
    if re.search(r"better than|worse than|compared to|\bvs\b|than my (old|previous)", t):
        return "comparison"
    if re.search(r"\bwish\b|should have|would be nice|hope they|needs? to add", t):
        return "suggestion"
    if len(t.split()) < 4:
        return "other"
    return {"negative": "complaint", "positive": "praise"}.get(sentiment, "other")


def top_words(texts, k: int = 15) -> list[list]:
    counts = Counter(w for t in texts for w in re.findall(r"[a-z]+", str(t).lower())
                     if w not in STOPWORDS and len(w) > 2)
    total = max(sum(counts.values()), 1)
    return [[w, round(c / total, 4)] for w, c in counts.most_common(k)]


def build(out=None) -> list[str]:
    """Write all mock files; returns the file names written."""
    out = out or mock_dir()
    out.mkdir(parents=True, exist_ok=True)
    seed = load_config()["split"]["random_seed"]
    rng = np.random.default_rng(seed)
    df = pd.read_csv(path("sample_file"))
    written = []

    def write_csv(kind, frame):
        name, cols = RESULT_FILES[kind]
        frame[cols].to_csv(out / name, index=False)
        written.append(name)

    # sentiment_predictions.csv (Jana)
    sentiment = _noisy(df["sentiment_label"], SENTIMENT_LABELS, 0.8, rng)
    write_csv("sentiment", pd.DataFrame({"review_id": df["review_id"], "model": "mock", "sentiment": sentiment,
                                         "confidence": rng.uniform(0.45, 1.0, len(df)).round(4)}))

    # topics.csv + topic_info.csv (Habiba): one topic per aspect
    aspects = df["review_clean"].map(rule_aspect)
    topic_id = {a: i for i, a in enumerate(ASPECT_LABELS)}
    labels_readable = {a: a.replace("_", " / ") for a in ASPECT_LABELS}
    write_csv("topics", pd.DataFrame({"review_id": df["review_id"], "topic_id": aspects.map(topic_id),
                                      "topic_label": aspects.map(labels_readable)}))
    info = [{"topic_id": topic_id[a], "topic_label": labels_readable[a],
             "top_words": ", ".join(w for w, _ in top_words(df.loc[aspects == a, "review_clean"], 8)),
             "size": int((aspects == a).sum())} for a in ASPECT_LABELS]
    write_csv("topic_info", pd.DataFrame(info))

    # intent_predictions.csv (Nada)
    intents = [rule_intent(t, s) for t, s in zip(df["review_text"], sentiment)]
    write_csv("intent", pd.DataFrame({"review_id": df["review_id"], "intent": intents,
                                      "confidence": rng.uniform(0.3, 0.95, len(df)).round(4)}))

    # keywords.json (Jana)
    keywords = {}
    for brand, g in df.assign(pred=sentiment).groupby("brand"):
        keywords[brand] = {"positive": top_words(g.loc[g["pred"] == "positive", "review_clean"]),
                           "negative": top_words(g.loc[g["pred"] == "negative", "review_clean"])}
    (out / RESULT_FILES["keywords"][0]).write_text(json.dumps(keywords, indent=2), encoding="utf-8")
    written.append(RESULT_FILES["keywords"][0])

    # competitor_summary.csv (Habiba); top_pain_points as "a; b; c"
    j = df.assign(pred=sentiment, aspect=aspects)
    rows = []
    for brand, g in j.groupby("brand"):
        neg = g[(g["pred"] == "negative") & (g["aspect"] != "other")]
        pains = "; ".join(labels_readable[a] for a in neg["aspect"].value_counts().index[:3])
        rows.append({"brand": brand, "n_reviews": len(g), "pct_positive": round((g["pred"] == "positive").mean() * 100, 1),
                     "pct_negative": round((g["pred"] == "negative").mean() * 100, 1),
                     "avg_rating": round(g["rating"].mean(), 2), "top_pain_points": pains})
    write_csv("competitors", pd.DataFrame(rows))

    # metrics_*.json for every model in the project
    fake = {("sentiment", "rnn"): 0.74, ("sentiment", "bilstm"): 0.80, ("sentiment", "gru"): 0.79,
            ("sentiment", "hmm"): 0.62}
    for (module, model), acc in fake.items():
        pred = _noisy(df["sentiment_label"], SENTIMENT_LABELS, acc, rng)
        metrics = _metrics(list(df["sentiment_label"]), pred, SENTIMENT_LABELS, module, model)
        (out / f"metrics_{module}_{model}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        written.append(f"metrics_{module}_{model}.json")
    hand = df.sample(250, random_state=seed)
    true_intent = [rule_intent(t, s) for t, s in zip(hand["review_text"], hand["sentiment_label"])]
    true_aspect = list(hand["review_clean"].map(rule_aspect))
    for module, model, labels, truth, acc in [("intent", "zeroshot", INTENT_LABELS, true_intent, 0.6),
                                             ("topics", "bertopic", ASPECT_LABELS, true_aspect, 0.55)]:
        metrics = _metrics(truth[:200], _noisy(truth[:200], labels, acc, rng), labels, module, model)
        (out / f"metrics_{module}_{model}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        written.append(f"metrics_{module}_{model}.json")
    return written


def main() -> None:
    written = build()
    print(f"wrote {len(written)} mock files to {mock_dir()}:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
