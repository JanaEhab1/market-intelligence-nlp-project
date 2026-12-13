"""Raw Kaggle CSV -> data/processed/{clean,train,test}.csv. Owner: Jana.

Run:  python -m mi.data.preprocess
This is the one hard blocker for the team (see CONTRACT.md), so it is
implemented first. Output columns are fixed by mi.common.schemas.
"""
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from mi.common import PROCESSED_COLUMNS, load_config, path

_URL = re.compile(r"https?://\S+|www\.\S+")
_NON_TEXT = re.compile(r"[^a-z0-9'!?.,\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lower-case, drop URLs and odd symbols, collapse spaces.

    Kept light on purpose: transformers want near-raw text; the LSTM
    pipeline can do its own extra tokenisation on top.
    """
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _NON_TEXT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def rating_to_sentiment(rating: int) -> str:
    return load_config()["labels"][int(rating)]


def normalise_brands(brand: pd.Series, product_name: pd.Series) -> pd.Series:
    """One name per brand; fill empty brands from the product name when possible."""
    pre = load_config()["preprocessing"]
    aliases = {k.lower(): v for k, v in pre.get("brand_aliases", {}).items()}
    drop = {b.lower() for b in pre.get("drop_brands", [])}

    raw = brand.astype("string").str.strip().str.lower()
    if pre.get("brand_from_product_name", False):
        known = set(raw.dropna()) - drop
        first_word = product_name.astype("string").str.split().str[0].str.lower()
        raw = raw.fillna(first_word.where(first_word.isin(known)))

    raw = raw.where(~raw.isin(drop))
    return raw.map(lambda b: aliases.get(b, b.title()) if isinstance(b, str) else pd.NA)


def build_clean(raw: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config()
    df = raw.rename(columns=cfg["dataset"]["columns"])
    df = df[list(cfg["dataset"]["columns"].values())].copy()

    df["brand"] = normalise_brands(df["brand"], df["product_name"])
    df = df.dropna(subset=["review_text", "rating", "brand"])
    df["rating"] = df["rating"].astype(int)
    df = df[df["rating"].between(1, 5)]
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df["review_clean"] = df["review_text"].map(clean_text)

    pre = cfg["preprocessing"]
    df = df[df["review_clean"].str.len() >= pre["min_review_chars"]]
    df = df.drop_duplicates(subset=[pre.get("dedupe_on", "review_clean")])

    counts = df["brand"].value_counts()
    df = df[df["brand"].isin(counts[counts >= pre["min_reviews_per_brand"]].index)]

    df["sentiment_label"] = df["rating"].map(rating_to_sentiment)
    df = df.reset_index(drop=True)
    df.insert(0, "review_id", df.index.astype(int))
    return df[PROCESSED_COLUMNS]


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = load_config()["split"]
    return train_test_split(
        df,
        test_size=s["test_size"],
        random_state=s["random_seed"],
        stratify=df[s["stratify_on"]],
    )


def main() -> None:
    raw_file = path("raw_file")
    if not raw_file.exists():
        raise SystemExit(f"{raw_file} not found. Run: python scripts/download_data.py")

    df = build_clean(pd.read_csv(raw_file))
    train, test = split(df)

    out = path("processed_dir")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "clean.csv", index=False)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)

    print(f"clean: {len(df):,} rows | train: {len(train):,} | test: {len(test):,}")
    print("brands:", df["brand"].nunique())
    print(df["sentiment_label"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
