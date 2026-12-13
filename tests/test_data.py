"""Tests for the data contract. Small hand-written fixture rows, not real data."""
import pandas as pd

from mi.common import PROCESSED_COLUMNS
from mi.common.schemas import SENTIMENT_LABELS
from mi.data.preprocess import build_clean, clean_text, rating_to_sentiment, split


def _raw(n_per_rating: int = 220) -> pd.DataFrame:
    # 220 x 5 ratings / 2 brands = 550 per brand, above min_reviews_per_brand (500)
    rows = []
    for r in range(1, 6):
        for i in range(n_per_rating):
            rows.append({
                "Product Name": f"Phone {i % 7}",
                "Brand Name": " samsung " if i % 2 else "apple",
                "Price": "199.99",
                "Rating": r,
                "Reviews": f"Review number {i} with rating {r}. Visit http://x.com",
                "Review Votes": 0,
            })
    rows.append({"Product Name": "P", "Brand Name": "Rare", "Price": None, "Rating": 5, "Reviews": "fine phone", "Review Votes": 0})
    rows.append({"Product Name": "P", "Brand Name": "apple", "Price": None, "Rating": 5, "Reviews": None, "Review Votes": 0})
    return pd.DataFrame(rows)


def test_clean_text():
    assert clean_text("  GREAT phone!!  see https://a.b/c ★★") == "great phone!! see"


def test_rating_mapping():
    assert [rating_to_sentiment(r) for r in range(1, 6)] == [
        "negative", "negative", "neutral", "positive", "positive"]


def test_build_clean_schema_and_filters():
    df = build_clean(_raw())
    assert list(df.columns) == PROCESSED_COLUMNS
    assert df["review_id"].is_unique
    assert set(df["sentiment_label"]) <= set(SENTIMENT_LABELS)
    assert set(df["brand"]) == {"Apple", "Samsung"}      # "Rare" dropped (too few reviews)
    assert df["review_text"].notna().all()


def test_normalise_brands():
    from mi.data.preprocess import normalise_brands

    brand = pd.Series(["LG Electronics", " samsung korea ltd", None, None, "Amazon.com, LLC *** KEEP PORules ACTIVE ***", "Foo"])
    product = pd.Series(["x", "y", "Apple iPhone 6 Gold", "Unknownbrand Phone", "z", "Foo One"])
    # "apple" is filled only because it exists as a brand elsewhere in the data
    brand2 = pd.concat([brand, pd.Series(["Apple"])], ignore_index=True)
    product2 = pd.concat([product, pd.Series(["Apple iPhone 7"])], ignore_index=True)
    out = normalise_brands(brand2, product2)
    assert out[0] == "LG"
    assert out[1] == "Samsung"
    assert out[2] == "Apple"
    assert pd.isna(out[3])          # unknown first word stays empty -> row dropped
    assert pd.isna(out[4])          # junk brand dropped
    assert out[5] == "Foo"


def test_copied_reviews_cannot_leak_into_test():
    raw = _raw()
    copy = raw.copy()
    copy["Product Name"] = copy["Product Name"] + " (Gold)"   # same reviews on another listing
    df = build_clean(pd.concat([raw, copy], ignore_index=True))
    assert df["review_clean"].is_unique
    tr, te = split(df)
    assert set(tr["review_clean"]).isdisjoint(te["review_clean"])


def test_split_is_stratified_and_reproducible():
    df = build_clean(_raw())
    tr1, te1 = split(df)
    tr2, te2 = split(df)
    assert len(te1) == round(len(df) * 0.2)
    assert set(tr1["review_id"]).isdisjoint(te1["review_id"])
    assert list(te1["review_id"]) == list(te2["review_id"])
    share = df["sentiment_label"].value_counts(normalize=True)
    share_te = te1["sentiment_label"].value_counts(normalize=True)
    assert (share - share_te).abs().max() < 0.02
