"""HMM sentiment classifier. Owner: Jana.

Part of the course requirement to use all of RNN, LSTM, GRU, HMM and
Transformer (see CONTRACT.md section 1).

Input : data/processed/train.csv, test.csv (column review_clean -> sentiment_label)
Model : one HMM per class (hmmlearn CategoricalHMM) over word ids
        (top ~2k TRAIN words, the rest -> <unk>), trained on a subset of train.
        A review gets the class whose HMM gives it the highest
        log-likelihood + log prior.
Output: models/sentiment_hmm.pkl (git-ignored)
        results/metrics_sentiment_hmm.json  (via mi.common.evaluation.evaluate)
        reports/figures/cm_sentiment_hmm.png
Run   : python -m mi.sentiment.hmm
Tests : tests/test_sentiment_hmm.py
"""


def train(train_df, n_states: int = 4):
    raise NotImplementedError


def predict(model, texts) -> tuple[list[str], list[float]]:
    """Return (labels, confidences) for each text."""
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
