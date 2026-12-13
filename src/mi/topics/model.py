"""Topic modelling with BERTopic (LDA as a comparison baseline). Owner: Habiba.

Input : data/processed/clean.csv (review_text / review_clean)
Output: results/topics.csv      -> columns in RESULT_FILES["topics"]
        results/topic_info.csv  -> columns in RESULT_FILES["topic_info"]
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
