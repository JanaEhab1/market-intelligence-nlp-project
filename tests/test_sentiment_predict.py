"""Tests for writing sentiment predictions in the hand-off format."""
import pandas as pd
import pytest

pytest.importorskip("torch")

from mi.common.schemas import RESULT_FILES, SENTIMENT_LABELS  # noqa: E402
from mi.sentiment import lstm, predict  # noqa: E402


def test_predict_all_format(tmp_path, monkeypatch):
    texts = ["great phone", "terrible battery", "it is ok", "great great", "terrible"]
    model = lstm.BiLSTMClassifier(lstm.build_vocab(texts, min_freq=1), embed_dim=8, hidden_dim=8)
    lstm.save(model, tmp_path / "m.pt")
    monkeypatch.setitem(predict.MODELS, "tiny", (lstm.load, "m.pt", "review_clean"))
    monkeypatch.setattr(predict, "path", lambda key: tmp_path)

    df = pd.DataFrame({"review_id": [10, 11, 12, 13, 14], "review_clean": texts})
    out = predict.predict_all(df, "tiny")

    assert list(out.columns) == RESULT_FILES["sentiment"][1]
    assert out.review_id.tolist() == [10, 11, 12, 13, 14]  # same order as the input
    assert set(out.sentiment) <= set(SENTIMENT_LABELS)
    assert out.confidence.between(0, 1).all()
    assert (out.model == "tiny").all()
