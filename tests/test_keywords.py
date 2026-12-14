"""Tests for keyword extraction, with a tiny fake embedder (no model download)."""
import numpy as np
import pandas as pd

from mi.keywords import extract

WORDS = ["great", "camera", "love", "battery", "broke", "return", "screen", "fast"]


def fake_embed(strings):
    """Bag-of-words vectors over WORDS (plus one 'other' slot), unit length."""
    vecs = np.zeros((len(strings), len(WORDS) + 1))
    for i, s in enumerate(strings):
        for tok in s.split():
            vecs[i, WORDS.index(tok) if tok in WORDS else -1] += 1
    return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)


POS = ["great camera love", "love great camera", "great fast camera", "love fast"] * 3
NEG = ["battery broke return", "screen broke", "return battery broke", "broke screen"] * 3


def test_top_keywords_pick_each_side():
    pos = [kw for kw, _ in extract.top_keywords(POS, NEG, fake_embed, k=3)]
    neg = [kw for kw, _ in extract.top_keywords(NEG, POS, fake_embed, k=3)]
    assert any("broke" in kw for kw in neg) and not any("broke" in kw for kw in pos)
    assert any(w in " ".join(pos) for w in ["great", "love", "camera"])


def test_top_keywords_k_and_stop_words():
    out = extract.top_keywords(POS, NEG, fake_embed, k=2, stop_words={"great"})
    assert len(out) == 2
    assert all("great" not in kw for kw, _ in out)
    assert all(isinstance(score, float) for _, score in out)


def test_is_english():
    assert extract.is_english("great phone and the battery is good")
    assert not extract.is_english("muy bueno el telefono llego en excelente estado")
    assert extract.is_english("excelente")  # one word is not enough to drop a review
    assert extract.is_english("")


def test_too_few_reviews_gives_empty_list():
    assert extract.top_keywords(["great camera"], NEG, fake_embed) == []


def test_keywords_per_brand_format():
    df = pd.DataFrame({
        "brand": ["Acme"] * 24,
        "sentiment_label": ["positive"] * 12 + ["negative"] * 12,
        "review_clean": POS + NEG,
    })
    out = extract.keywords_per_brand(df, fake_embed, k=3)
    assert set(out) == {"Acme"} and set(out["Acme"]) == {"positive", "negative"}
    for side in ("positive", "negative"):
        assert all(isinstance(kw, str) and isinstance(s, float) for kw, s in out["Acme"][side])
