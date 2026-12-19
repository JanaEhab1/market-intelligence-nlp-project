"""Tests for Habiba's competitor analysis. They use small made-up tables, so
they need no real data; one test also runs on the committed mock files."""
import pandas as pd
import pytest

from mi.common.config import path
from mi.common.schemas import RESULT_FILES
from mi.competitors import analysis as ca


def rows(brand, aspect, sentiment, n, rating=3):
    return [{"review_id": None, "brand": brand, "rating": rating, "sentiment": sentiment,
             "aspect": aspect} for _ in range(n)]


@pytest.fixture
def joined():
    data = (
        # brand A: battery is its problem, camera is fine
        rows("A", "battery", "negative", 8, 1) + rows("A", "battery", "positive", 2, 5)
        + rows("A", "camera", "negative", 1, 2) + rows("A", "camera", "positive", 9, 5)
        + rows("A", "other", "negative", 20, 1)   # "other" must never be a pain point
        # brand B: the opposite
        + rows("B", "battery", "negative", 2, 2) + rows("B", "battery", "positive", 8, 4)
        + rows("B", "camera", "negative", 6, 1) + rows("B", "camera", "neutral", 4, 3)
    )
    df = pd.DataFrame(data)
    df["review_id"] = range(len(df))
    return df


def test_readable_round_trip():
    assert ca.readable("delivery_seller") == "delivery / seller"
    assert ca._to_aspect("delivery / seller") == "delivery_seller"
    assert ca._to_aspect("battery") == "battery"


def test_brand_summary_contract_and_numbers(joined):
    s = ca.brand_summary(joined).set_index("brand")
    assert list(s.reset_index().columns) == RESULT_FILES["competitors"][1]
    assert s.loc["A", "n_reviews"] == 40
    assert s.loc["A", "pct_negative"] == round(100 * 29 / 40, 1)
    assert s.loc["A", "pct_positive"] == round(100 * 11 / 40, 1)
    assert s.loc["A", "top_pain_points"] == "battery; camera"
    assert s.loc["B", "top_pain_points"] == "camera; battery"


def test_pain_points_order_and_shares(joined):
    p = ca.pain_points(joined, "A", k=5)
    assert p["aspect"].tolist() == ["battery", "camera"]
    assert p["negative_reviews"].tolist() == [8, 1]
    assert p.loc[0, "share_of_negatives"] == round(100 * 8 / 29, 1)  # 29 negatives incl. "other"
    assert p.loc[0, "pct_negative"] == 80.0
    assert ca.pain_points(joined, "A", k=1)["aspect"].tolist() == ["battery"]


def test_aspect_table_gap_is_against_other_brands(joined):
    t = ca.aspect_table(joined, min_cell=5).set_index(["brand", "aspect"])
    assert "other" not in t.index.get_level_values("aspect")
    # A battery: 80% negative; the other brand (B): 20% -> +60 points, A's weakness
    assert t.loc[("A", "battery"), "market_pct_negative"] == 20.0
    assert t.loc[("A", "battery"), "gap_pp"] == 60.0
    assert t.loc[("A", "battery"), "verdict"] == "biggest weakness"
    assert t.loc[("A", "camera"), "verdict"] == "biggest strength"
    # too few reviews -> no comparison
    small = ca.aspect_table(joined, min_cell=11)
    assert small["gap_pp"].isna().all() and (small["verdict"] == "").all()


def test_opportunities_counts_brands(joined):
    o = ca.opportunities(joined, k=1).set_index("aspect")
    assert o.loc["battery", "negative_reviews"] == 10
    assert o.loc["camera", "negative_reviews"] == 7
    assert o.loc["battery", "brands_with_it_in_top"] == 1  # A's top-1 only
    assert o.loc["camera", "brands_with_it_in_top"] == 1   # B's top-1 only
    assert "suggestions" not in o  # no intent column -> no suggestion count

    with_intent = joined.assign(intent=["suggestion"] * 3 + ["complaint"] * (len(joined) - 3))
    assert ca.opportunities(with_intent).set_index("aspect").loc["battery", "suggestions"] == 3


def test_load_joined_on_mock_files():
    df = ca.load_joined(path("results_dir") / "mock", path("sample_file"))
    assert len(df) == pd.read_csv(path("sample_file")).shape[0]
    assert {"brand", "rating", "sentiment", "aspect", "intent"} <= set(df.columns)
    assert df["aspect"].isin(ca.ASPECT_LABELS).all()  # "delivery / seller" mapped back


def test_run_writes_all_outputs(joined, tmp_path):
    out = ca.run(joined, tmp_path / "results", tmp_path / "figures")
    assert (tmp_path / "results" / RESULT_FILES["competitors"][0]).exists()
    for name in ("competitor_aspects.csv", "competitor_opportunities.csv"):
        assert (tmp_path / "results" / name).exists()
    for name in ("competitors_sentiment.png", "competitors_aspect_gap.png", "competitors_opportunities.png"):
        assert (tmp_path / "figures" / name).stat().st_size > 0
    saved = pd.read_csv(tmp_path / "results" / RESULT_FILES["competitors"][0])
    assert saved["brand"].tolist() == out["summary"]["brand"].tolist()
