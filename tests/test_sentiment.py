"""Tests for the BiLSTM sentiment baseline (tiny hand-written data, runs in seconds)."""
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from mi.common.schemas import SENTIMENT_LABELS  # noqa: E402
from mi.sentiment import lstm  # noqa: E402

TEXTS = ["great phone love it", "great battery", "terrible phone broke",
         "terrible screen", "it is ok", "ok phone"]
LABELS = ["positive", "positive", "negative", "negative", "neutral", "neutral"]


def test_tokenize():
    assert lstm.tokenize("Great phone, 5 STARS!") == ["great", "phone", "5", "stars"]


def test_build_vocab_special_tokens_and_min_freq():
    vocab = lstm.build_vocab(TEXTS, min_freq=2)
    assert vocab[lstm.PAD] == 0 and vocab[lstm.UNK] == 1
    assert {"great", "phone", "terrible", "ok"} <= vocab.keys()  # seen 2+ times
    assert "battery" not in vocab                                # seen once
    assert sorted(vocab.values()) == list(range(len(vocab)))     # ids 0..n-1


def test_build_vocab_max_size():
    assert len(lstm.build_vocab(TEXTS, min_freq=1, max_size=5)) == 5


def test_encode_unknown_truncate_and_empty():
    vocab = lstm.build_vocab(TEXTS)
    assert lstm.encode("great xyz", vocab) == [vocab["great"], 1]
    assert len(lstm.encode("great " * 500, vocab)) == lstm.MAX_LEN
    assert lstm.encode("", vocab) == [1]  # never an empty sequence


def test_predict_shapes_untrained():
    model = lstm.BiLSTMClassifier(lstm.build_vocab(TEXTS), embed_dim=8, hidden_dim=8)
    labels, conf = lstm.predict(model, ["great phone", "terrible", "a much longer review text here"])
    assert len(labels) == len(conf) == 3
    assert set(labels) <= set(SENTIMENT_LABELS)
    assert all(0.333 <= c <= 1 for c in conf)  # max of 3 probabilities, rounded to 4 digits


def test_neutral_scale_lowers_neutral_and_is_saved(tmp_path):
    model = lstm.BiLSTMClassifier(lstm.build_vocab(TEXTS, min_freq=1), embed_dim=8, hidden_dim=8)
    model.class_scale[lstm.LABEL2ID["neutral"]] = 0.0  # extreme case: never neutral
    labels, conf = lstm.predict(model, TEXTS)
    assert "neutral" not in labels
    assert all(0 < c <= 1 for c in conf)
    lstm.save(model, tmp_path / "m.pt")
    assert lstm.load(tmp_path / "m.pt").class_scale == model.class_scale


def test_train_save_load_roundtrip(tmp_path):
    df = pd.DataFrame({"review_clean": TEXTS * 5, "sentiment_label": LABELS * 5})
    model = lstm.train(df, val_df=df, epochs=2, verbose=False)
    file = tmp_path / "m.pt"
    lstm.save(model, file)
    again = lstm.load(file)
    assert lstm.predict(model, TEXTS) == lstm.predict(again, TEXTS)
