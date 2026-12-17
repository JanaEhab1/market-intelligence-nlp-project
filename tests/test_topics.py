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
