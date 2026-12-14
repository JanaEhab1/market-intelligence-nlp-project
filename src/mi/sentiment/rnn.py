"""RNN sentiment classifier. Owner: Nada.

Part of the course requirement to use all of RNN, LSTM, GRU, HMM and
Transformer (see CONTRACT.md section 1). All sentiment models use the same
data, so the report can compare them on the same test set.

Input : data/processed/train.csv, test.csv (column review_clean -> sentiment_label,
        labels from mi.common.schemas.SENTIMENT_LABELS)
Model : embedding -> plain RNN (nn.RNN) -> linear layer over 3 classes
        - build the vocabulary from TRAIN only
        - hold out a validation split from TRAIN (never test) for early stopping
        - class weights in the loss (neutral is only ~9% of reviews)
Output: models/sentiment_rnn.pt (git-ignored)
        results/metrics_sentiment_rnn.json  (via mi.common.evaluation.evaluate,
        module="sentiment", model="rnn", on the FULL test set)
        reports/figures/cm_sentiment_rnn.png
Run   : python -m mi.sentiment.rnn
Tests : tests/test_sentiment_rnn.py
Note  : write your own code; do not import other sentiment files.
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
