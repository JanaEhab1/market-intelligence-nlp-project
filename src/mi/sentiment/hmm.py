"""HMM sentiment classifier.

Input : data/processed/train.csv, test.csv (column review_clean -> sentiment_label)
Output: models/sentiment_hmm.pkl
        results/metrics_sentiment_hmm.json  (via mi.common.evaluation.evaluate)
        reports/figures/cm_sentiment_hmm.png
Run   : python -m mi.sentiment.hmm

How it works:
  An HMM is a *generative* model: it learns how the reviews of one class are
  written, word after word. A few hidden states (e.g. "praising", "describing
  a problem") each have their own word probabilities, and the model learns how
  likely it is to move from one state to the next.

  1. Build a vocabulary of the 3,000 most frequent TRAIN words; any other word -> <unk>.
  2. Train one HMM per class (negative, neutral, positive) on reviews of that
     class only (Baum-Welch / EM, hmmlearn CategoricalHMM).
  3. For a new review, ask each HMM how likely it is to have written it
     (log-likelihood), add the class prior (how common the class is), and pick
     the class with the highest score.

Settings (chosen on a validation split taken from train, never test):
  2 hidden states, 3,000 words, 6,000 reviews per class, reviews cut at 100 words.
  More states (3, 4) scored lower: they need more data than this.
"""
import argparse
import logging
import pickle
from collections import Counter

import numpy as np
import pandas as pd
from hmmlearn.hmm import CategoricalHMM

from mi.common.config import load_config, path
from mi.common.schemas import SENTIMENT_LABELS
from mi.sentiment.lstm import LABEL_COL, TEXT_COL, tokenize

logging.getLogger("hmmlearn").setLevel(logging.ERROR)  # hide "not converging" chatter

UNK = 0  # id of every word outside the vocabulary


class HMMSentiment:
    """One CategoricalHMM per sentiment class plus the class priors."""

    def __init__(self, vocab: dict[str, int], hmms: dict, log_prior: dict, max_len: int):
        self.vocab, self.hmms, self.log_prior, self.max_len = vocab, hmms, log_prior, max_len

    def encode(self, text: str) -> np.ndarray:
        ids = [self.vocab.get(tok, UNK) for tok in tokenize(text)[: self.max_len]] or [UNK]
        return np.array(ids).reshape(-1, 1)  # hmmlearn wants one column

    def scores(self, texts) -> np.ndarray:
        """Per-word score of each class, shape (n_texts, 3).

        log P(review | class) + log P(class), divided by the review length so
        long and short reviews give comparable confidences (the best class
        does not change).
        """
        out = np.zeros((len(texts), len(SENTIMENT_LABELS)))
        for i, text in enumerate(texts):
            x = self.encode(text)
            for j, label in enumerate(SENTIMENT_LABELS):
                out[i, j] = (self.hmms[label].score(x) + self.log_prior[label]) / len(x)
        return out


def build_vocab(texts, size: int = 3000) -> dict[str, int]:
    counts = Counter(tok for text in texts for tok in tokenize(text))
    return {word: i + 1 for i, (word, _) in enumerate(counts.most_common(size - 1))}


def train(train_df, n_states: int = 2, vocab_size: int = 3000, per_class: int = 6000,
          max_len: int = 100, n_iter: int = 30, seed: int = 42, verbose: bool = True) -> HMMSentiment:
    vocab = build_vocab(train_df[TEXT_COL], vocab_size)
    priors = train_df[LABEL_COL].value_counts(normalize=True)
    model = HMMSentiment(vocab, {}, {c: float(np.log(priors[c])) for c in SENTIMENT_LABELS}, max_len)

    for label in SENTIMENT_LABELS:
        rows = train_df[train_df[LABEL_COL] == label]
        rows = rows.sample(min(per_class, len(rows)), random_state=seed)
        seqs = [model.encode(t) for t in rows[TEXT_COL]]
        hmm = CategoricalHMM(n_components=n_states, n_features=vocab_size, n_iter=n_iter,
                             tol=1e-3, random_state=seed)
        hmm.fit(np.concatenate(seqs), [len(s) for s in seqs])
        # Smoothing: a word never seen in this class must not get probability 0,
        # or one rare word would make the whole review "impossible" for the class.
        emis = hmm.emissionprob_ + 1e-6
        hmm.emissionprob_ = emis / emis.sum(axis=1, keepdims=True)
        model.hmms[label] = hmm
        if verbose:
            print(f"trained HMM for {label}: {len(seqs):,} reviews, {n_states} states")
    return model


def predict(model: HMMSentiment, texts) -> tuple[list[str], list[float]]:
    """Return (labels, confidences) for each text."""
    texts = list(texts)
    if not texts:
        return [], []
    s = model.scores(texts)
    probs = np.exp(s - s.max(axis=1, keepdims=True))  # softmax over the 3 classes
    probs /= probs.sum(axis=1, keepdims=True)
    labels = [SENTIMENT_LABELS[i] for i in probs.argmax(axis=1)]
    return labels, probs.max(axis=1).round(4).tolist()


def save(model: HMMSentiment, file) -> None:
    with open(file, "wb") as f:
        pickle.dump(model, f)


def load(file) -> HMMSentiment:
    with open(file, "rb") as f:
        return pickle.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the HMM sentiment model.")
    parser.add_argument("--per-class", type=int, default=6000,
                        help="training reviews per class (smaller = faster)")
    parser.add_argument("--states", type=int, default=2)
    args = parser.parse_args()

    seed = load_config()["split"]["random_seed"]
    train_df = pd.read_csv(path("processed_dir") / "train.csv")
    test_df = pd.read_csv(path("processed_dir") / "test.csv")

    model = train(train_df, n_states=args.states, per_class=args.per_class, seed=seed)
    out = path("models_dir")
    out.mkdir(parents=True, exist_ok=True)
    save(model, out / "sentiment_hmm.pkl")

    from mi.common.evaluation import evaluate

    y_pred, _ = predict(model, test_df[TEXT_COL].fillna(""))
    metrics = evaluate(test_df[LABEL_COL].tolist(), y_pred, labels=SENTIMENT_LABELS,
                       module="sentiment", model="hmm")
    print(f"TEST  accuracy={metrics['accuracy']:.4f}  macro-F1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    # Run the imported module, so the pickle names the class as mi.sentiment.hmm.HMMSentiment
    # and other scripts (e.g. the dashboard) can load it.
    from mi.sentiment import hmm

    hmm.main()
