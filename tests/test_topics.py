"""Tests for the topics module (Habiba)."""
import pandas as pd
import pytest

from mi.topics.label_sheet import check_labels, finalize, make_sheet


@pytest.fixture
def sample():
    return pd.DataFrame({
        "review_id": [3, 1, 2, 9],
        "brand": ["LG", "BLU", "Apple", "LG"],
        "rating": [1, 5, 3, 4],
        "review_text": ["battery dies", "great camera", "ok", "fine"],
    })


def test_make_sheet_keeps_only_ids_sorted_with_empty_aspect(sample):
    sheet = make_sheet(sample, [1, 2, 3])
    assert sheet["review_id"].tolist() == [1, 2, 3]
    assert list(sheet.columns) == ["review_id", "brand", "rating", "review_text", "aspect"]
    assert (sheet["aspect"] == "").all()


def test_finalize_accepts_a_complete_sheet(sample):
    sheet = make_sheet(sample, [1, 2, 3])
    sheet["aspect"] = ["camera", " other ", "battery"]
    out = finalize(sheet, [1, 2, 3])
    assert list(out.columns) == ["review_id", "aspect"]
    assert out["aspect"].tolist() == ["camera", "other", "battery"]


def test_check_labels_reports_blank_unknown_and_missing(sample):
    sheet = make_sheet(sample, [1, 2])
    sheet["aspect"] = ["", "Battery"]  # blank + wrong spelling
    problems = " ".join(check_labels(sheet, [1, 2, 3]))
    assert "missing" in problems
    assert "no aspect" in problems
    assert "'Battery'" in problems
    with pytest.raises(ValueError):
        finalize(sheet, [1, 2, 3])


# ---- BERTopic helpers (no model download: fake unit vectors) ----
import numpy as np

from mi.topics.model import (
    OUTLIER_TOPIC, assign_topics, dev_test_split, label_topics, topic_centroids,
)


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def test_label_topics_uses_threshold_and_marks_outliers_other():
    aspects = ["battery", "camera"]
    sims = {0: np.array([0.9, 0.1]), 1: np.array([0.2, 0.3])}
    labels = label_topics(sims, threshold=0.5, aspects=aspects)
    assert labels[0] == "battery"
    assert labels[1] == "other"  # best match 0.3 is below the threshold
    assert labels[OUTLIER_TOPIC] == "other"


def test_outliers_move_to_nearest_topic_only_when_asked():
    emb = np.stack([_unit([1, 0]), _unit([1, 0.1]), _unit([0, 1]), _unit([0.1, 1])])
    topics = np.array([0, OUTLIER_TOPIC, 1, OUTLIER_TOPIC])
    cents = topic_centroids(topics, emb)
    assert (assign_topics(topics, emb, cents, "other") == topics).all()
    assert assign_topics(topics, emb, cents, "nearest").tolist() == [0, 0, 1, 1]


def test_dev_test_split_is_50_200_and_repeatable():
    labeled = pd.DataFrame({"review_id": range(250), "aspect": ["other"] * 250})
    dev, test = dev_test_split(labeled)
    dev2, _ = dev_test_split(labeled)
    assert len(dev) == 50 and len(test) == 200
    assert set(dev["review_id"]).isdisjoint(test["review_id"])
    assert dev["review_id"].tolist() == dev2["review_id"].tolist()
