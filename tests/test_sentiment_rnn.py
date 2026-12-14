"""Tests for Nada's sentiment RNN (tiny hand-written data, no real dataset needed)."""
import pandas as pd
import torch

from mi.common.schemas import SENTIMENT_LABELS
from mi.sentiment import rnn

TEXTS = {
    "positive": ["great phone love it", "excellent battery great screen", "love the camera great value",
                 "works great very happy"],
    "negative": ["terrible phone broke fast", "battery died awful", "screen cracked terrible seller",
                 "stopped working waste of money"],
    "neutral": ["phone is ok", "it is fine for the price", "average phone nothing special", "ok but slow"],
}


def tiny_df():
    rows = [(t, label) for label, texts in TEXTS.items() for t in texts]
    return pd.DataFrame(rows, columns=["review_clean", "sentiment_label"])


def test_tokenize_splits_punctuation():
    assert rnn.tokenize("Great phone!! Don't buy.") == ["great", "phone", "!", "!", "don't", "buy"]
    assert rnn.tokenize(float("nan")) == []


def test_build_vocab_special_ids_and_limits():
    vocab = rnn.build_vocab(["a a b", "a b c"], min_freq=2)
    assert vocab["<pad>"] == 0 and vocab["<unk>"] == 1
    assert set(vocab) == {"<pad>", "<unk>", "a", "b"}  # c appears once -> dropped
    assert vocab["a"] == 2  # most frequent first
    assert len(rnn.build_vocab(["a b c d e f"] * 3, max_size=4)) == 4


def test_texts_to_tensor_pads_truncates_and_handles_unknown():
    vocab = {"<pad>": 0, "<unk>": 1, "good": 2}
    x = rnn.texts_to_tensor(["good zzz", "good " * 10, ""], vocab, max_len=5)
    assert x.shape == (3, 5)
    assert x[0].tolist() == [2, 1, 0, 0, 0]
    assert x[1].tolist() == [2] * 5
    assert x[2].tolist() == [1, 0, 0, 0, 0]  # empty review -> one <unk>, never all padding


def test_model_ignores_padding():
    model = rnn.RNNClassifier(vocab_size=10).eval()
    short = torch.tensor([[3, 4, 0, 0]])
    longer_pad = torch.tensor([[3, 4, 0, 0, 0, 0, 0]])
    assert torch.allclose(model(short), model(longer_pad), atol=1e-6)


def test_train_predict_save_load(tmp_path):
    df = tiny_df()
    model = rnn.train(df, val_df=df, epochs=2, batch_size=4, seed=0, verbose=False)
    labels, conf = rnn.predict(model, ["great phone", "terrible battery", "never seen words"])
    assert len(labels) == len(conf) == 3
    assert all(label in SENTIMENT_LABELS for label in labels)
    assert all(0.0 <= c <= 1.0 for c in conf)

    file = tmp_path / "rnn.pt"
    rnn.save(model, file)
    again = rnn.load(file)
    assert rnn.predict(again, ["great phone", "terrible battery", "never seen words"])[0] == labels
