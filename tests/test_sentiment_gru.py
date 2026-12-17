"""Tests for Habiba's GRU sentiment model. They use a tiny made-up data set,
so they run in seconds and need no downloaded data."""
import numpy as np
import pandas as pd
import pytest
import torch

from mi.common.schemas import SENTIMENT_LABELS
from mi.sentiment import gru

REVIEWS = [
    ("love this phone great screen", "positive"),
    ("great battery and fast love it", "positive"),
    ("excellent camera great price", "positive"),
    ("very happy works great", "positive"),
    ("awful phone stopped working", "negative"),
    ("terrible battery died in a week", "negative"),
    ("screen broke awful seller", "negative"),
    ("do not buy terrible waste", "negative"),
    ("it is ok nothing special", "neutral"),
    ("average phone for the price", "neutral"),
    ("ok phone a bit slow", "neutral"),
    ("fine but battery is ok", "neutral"),
]


@pytest.fixture
def tiny_df():
    return pd.DataFrame(REVIEWS, columns=[gru.TEXT_COL, gru.LABEL_COL])


def test_tokenize_keeps_contractions_and_marks():
    assert gru.tokenize("Love it!! Don't buy.") == ["love", "it", "!", "!", "don't", "buy"]
    assert gru.tokenize(None) == [] and gru.tokenize(float("nan")) == []


def test_build_vocab_order_and_limits():
    vocab = gru.build_vocab(["b a a", "a b c"], min_freq=2)
    assert vocab == {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}  # c is too rare
    assert len(gru.build_vocab(["w x y z"] * 3, max_size=3)) == 3  # specials count


def test_to_ids_unknown_truncation_and_empty():
    vocab = {"<pad>": 0, "<unk>": 1, "good": 2}
    assert gru.to_ids("good phone", vocab) == [2, 1]
    assert gru.to_ids("good " * 10, vocab, max_tokens=3) == [2, 2, 2]
    assert gru.to_ids("", vocab) == [1]  # never an empty sequence


def test_pad_shapes():
    x, lengths = gru.pad([[2, 3, 4], [5]])
    assert x.tolist() == [[2, 3, 4], [5, 0, 0]]
    assert lengths.tolist() == [3, 1]


def test_padding_does_not_change_output():
    torch.manual_seed(0)
    model = gru.GRUSentiment(vocab_size=20).eval()
    a = model(torch.tensor([[4, 5, 6]]), torch.tensor([3]))
    b = model(torch.tensor([[4, 5, 6, 0, 0, 0]]), torch.tensor([3]))
    assert torch.allclose(a, b, atol=1e-6)


def test_length_batches_cover_every_row_once():
    lengths = [5, 1, 9, 3, 3, 7, 2]
    for rng in (None, np.random.default_rng(0)):
        batches = gru.length_batches(lengths, batch_size=3, rng=rng)
        assert sorted(np.concatenate(batches).tolist()) == list(range(len(lengths)))


def test_neutral_bias_changes_decisions():
    logp = np.log(np.array([[0.30, 0.40, 0.30], [0.10, 0.20, 0.70]]))
    assert gru.decide(logp).tolist() == [1, 2]
    assert gru.decide(logp, neutral_bias=-1.0).tolist() == [0, 2]
    # true labels say row 0 is negative, so a negative bias must be chosen
    bias, f1 = gru.tune_neutral_bias(logp, np.array([0, 2]))
    assert bias < 0 and f1 == 1.0


def test_train_predict_save_load(tiny_df, tmp_path):
    model = gru.train(tiny_df, val_df=tiny_df, epochs=3, batch_size=4, seed=0, verbose=False)
    texts = ["great phone love it", "awful terrible", "words never seen", ""]
    labels, conf = gru.predict(model, texts)
    assert len(labels) == len(conf) == len(texts)
    assert set(labels) <= set(SENTIMENT_LABELS)
    assert all(0.0 < c <= 1.0 for c in conf)
    assert gru.predict(model, []) == ([], [])

    gru.save(model, tmp_path / "gru.pt")
    again = gru.load(tmp_path / "gru.pt")
    assert gru.predict(again, texts) == (labels, conf)
    assert again.neutral_bias == model.neutral_bias
