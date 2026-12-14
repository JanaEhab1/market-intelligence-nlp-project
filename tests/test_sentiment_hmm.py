"""Tests for the HMM sentiment model (tiny hand-written data)."""
import pandas as pd
import pytest

pytest.importorskip("hmmlearn")

from mi.common.schemas import SENTIMENT_LABELS  # noqa: E402
from mi.sentiment import hmm  # noqa: E402

TEXTS = ["great phone love it", "great battery love", "terrible phone broke",
         "terrible screen broke", "it is ok", "ok phone it is"]
LABELS = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
DF = pd.DataFrame({"review_clean": TEXTS * 5, "sentiment_label": LABELS * 5})


@pytest.fixture(scope="module")
def model():
    return hmm.train(DF, n_states=2, vocab_size=20, per_class=50, n_iter=5, verbose=False)


def test_vocab_keeps_id_zero_for_unknown():
    vocab = hmm.build_vocab(TEXTS, size=5)
    assert len(vocab) == 4 and hmm.UNK not in vocab.values()


def test_predict_shapes(model):
    labels, conf = hmm.predict(model, ["great phone", "xyz unknown words", ""])
    assert len(labels) == len(conf) == 3
    assert set(labels) <= set(SENTIMENT_LABELS)
    assert all(0.333 <= c <= 1 for c in conf)  # max of 3 probabilities, rounded to 4 digits


def test_learns_tiny_data(model):
    labels, _ = hmm.predict(model, ["great love", "terrible broke"])
    assert labels == ["positive", "negative"]


def test_save_load(model, tmp_path):
    hmm.save(model, tmp_path / "m.pkl")
    assert hmm.predict(hmm.load(tmp_path / "m.pkl"), TEXTS) == hmm.predict(model, TEXTS)
