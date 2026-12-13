"""Topic modelling with BERTopic (LDA as a comparison baseline). Owner: Habiba.

Input : data/processed/clean.csv (review_text / review_clean)
Evaluation (so topics get accuracy + a confusion matrix like the other models):
  1. Agree on an aspect list (e.g. battery, camera, screen, price, performance,
     delivery/seller, durability, other).
  2. Hand-label 250 reviews from data/sample/sample.csv
     -> data/sample/aspects_labeled.csv (review_id, aspect). Commit it.
  3. Map each discovered topic to one aspect, then compare BERTopic vs LDA
     on the 250 labels with mi.common.evaluation.evaluate(). Also report topic coherence.
Output: results/topics.csv      -> columns in RESULT_FILES["topics"]
        results/topic_info.csv  -> columns in RESULT_FILES["topic_info"]
        results/metrics_topics_bertopic.json, results/metrics_topics_lda.json
        reports/figures/topics_*.png
Run   : python -m mi.topics.model
Note  : give every topic a short human label (e.g. "battery life") in topic_label;
        the dashboard and the competitor analysis show these labels.
"""


def fit_topics(texts, n_topics: int | None = None):
    raise NotImplementedError


def label_topics(topic_model) -> dict[int, str]:
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
