"""BiLSTM baseline sentiment classifier. Owner: Jana.

Input : data/processed/train.csv, test.csv (column review_clean -> sentiment_label)
Output: models/sentiment_bilstm.pt
        results/metrics_sentiment_bilstm.json  (via mi.common.evaluation.evaluate)
        reports/figures/cm_sentiment_bilstm.png
Run   : python -m mi.sentiment.lstm
"""


def build_vocab(texts, min_freq: int = 2, max_size: int = 30_000) -> dict[str, int]:
    raise NotImplementedError


def train(train_df, val_df=None, epochs: int = 5):
    raise NotImplementedError


def predict(model, texts) -> tuple[list[str], list[float]]:
    """Return (labels, confidences) for each text."""
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
