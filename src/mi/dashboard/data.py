"""Loading the hand-off files for the dashboard. Owner: Nada.

Reads ONLY files in results/ (or results/mock/) plus the review table
(data/processed/clean.csv, or data/sample/sample.csv for mocks). It never
imports another member's code. A missing file gives None, so every page can
show a "not available yet" note instead of crashing.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from mi.common import RESULT_FILES, path

REVIEW_COLUMNS = ["review_id", "product_name", "brand", "price", "rating", "review_text", "sentiment_label"]


def results_dir(mock: bool) -> Path:
    return path("results_dir") / "mock" if mock else path("results_dir")


def _mtime(file: Path) -> float:
    """Part of the cache key, so a re-generated file is re-read."""
    return file.stat().st_mtime if file.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_csv(file: str, mtime: float, usecols: tuple | None = None) -> pd.DataFrame:
    return pd.read_csv(file, usecols=list(usecols) if usecols else None)


def reviews(mock: bool) -> tuple[pd.DataFrame | None, str]:
    """The review table and where it came from."""
    clean = path("processed_dir") / "clean.csv"
    sample = path("sample_file")
    file = sample if mock or not clean.exists() else clean
    if not file.exists():
        return None, "missing"
    return _read_csv(str(file), _mtime(file), tuple(REVIEW_COLUMNS)), file.name


def result(kind: str, mock: bool) -> pd.DataFrame | None:
    """One results CSV by its RESULT_FILES key, e.g. result("intent", mock=True)."""
    name, columns = RESULT_FILES[kind]
    file = results_dir(mock) / name
    if not file.exists():
        return None
    df = _read_csv(str(file), _mtime(file))
    missing = [c for c in columns if c not in df.columns]
    if missing:
        st.error(f"{name} does not have the expected columns: missing {missing}")
        return None
    return df[columns]


@st.cache_data(show_spinner=False)
def _read_json(file: str, mtime: float):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def keywords(mock: bool) -> dict | None:
    file = results_dir(mock) / RESULT_FILES["keywords"][0]
    return _read_json(str(file), _mtime(file)) if file.exists() else None


def metrics(mock: bool) -> dict[str, dict]:
    """All metrics_<module>_<model>.json files, keyed by "<module>_<model>"."""
    out = {}
    for file in sorted(results_dir(mock).glob("metrics_*.json")):
        out[file.stem.removeprefix("metrics_")] = _read_json(str(file), _mtime(file))
    return out


def figure(name: str) -> Path | None:
    """A PNG from reports/figures (real runs only), e.g. figure("cm_sentiment_rnn.png")."""
    file = path("figures_dir") / name
    return file if file.exists() else None


def joined(mock: bool) -> pd.DataFrame | None:
    """Reviews + predicted sentiment + topic + intent, joined on review_id (left join)."""
    base, _ = reviews(mock)
    if base is None:
        return None
    df = base.copy()
    sent = result("sentiment", mock)
    if sent is not None:
        # The file should hold one "best" model; if several are present keep the most common one.
        sent = sent[sent["model"] == sent["model"].mode().iat[0]]
        df = df.merge(sent[["review_id", "sentiment"]], on="review_id", how="left")
    else:
        df["sentiment"] = df["sentiment_label"]  # fall back to the star-based label
    topics = result("topics", mock)
    if topics is not None:
        df = df.merge(topics[["review_id", "topic_label"]], on="review_id", how="left")
    intent = result("intent", mock)
    if intent is not None:
        df = df.merge(intent[["review_id", "intent"]], on="review_id", how="left")
    return df
