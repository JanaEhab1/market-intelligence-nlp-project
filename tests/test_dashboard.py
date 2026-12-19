"""Nada's dashboard: every page renders on the mock files without an exception."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from mi.common import RESULT_FILES, ROOT
from mi.common.schemas import INTENT_LABELS
from mi.dashboard import mock

PAGES = ["overview", "brand_view", "competitors", "intent", "models", "try_it"]


@pytest.fixture(scope="module")
def mock_files():
    return mock.build()


def test_mock_files_follow_the_contract(mock_files):
    for kind, (name, columns) in RESULT_FILES.items():
        assert name in mock_files, name
        if columns:
            assert list(pd.read_csv(mock.mock_dir() / name).columns) == columns, name
    intents = pd.read_csv(mock.mock_dir() / "intent_predictions.csv")["intent"]
    assert set(intents) <= set(INTENT_LABELS)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_on_mocks(mock_files, page):
    at = AppTest.from_string(f"from mi.dashboard import views\nviews.{page}(True)\n", default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]


def test_app_with_navigation_renders(mock_files):
    at = AppTest.from_file(str(ROOT / "src" / "mi" / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.toggle[0].label == "Use mock data"


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_on_real_results(page):
    """Real mode: the committed results/ files (and clean.csv, or sample.csv if it is missing).
    A missing hand-off file must give a "not available yet" note, never an exception."""
    at = AppTest.from_string(f"from mi.dashboard import views\nviews.{page}(False)\n", default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]


def test_try_it_zero_shot_uses_saved_settings(monkeypatch):
    """The Try it page must decide like classify(): with the saved template, multi_label and
    both thresholds (v2), not with older defaults."""
    from mi.intent import classify

    calls = {}
    monkeypatch.setattr(classify, "load_settings", lambda: {
        "template": "T {}.", "threshold": 0.5, "rare_threshold": 0.9, "multi_label": True})

    def fake_score(texts, template, pipe=None, multi_label=None, **_):
        calls.update(template=template, multi_label=multi_label)
        return [{"complaint": 0.6, "praise": 0.1, "suggestion": 0.2, "comparison": 0.85}]

    monkeypatch.setattr(classify, "score", fake_score)
    real_decide = classify.decide
    monkeypatch.setattr(classify, "decide", lambda s, t, r=0.0: calls.update(rare=r) or real_decide(s, t, r))
    from mi.dashboard import views
    monkeypatch.setattr(views, "_zero_shot", lambda: None)

    at = AppTest.from_string("from mi.dashboard import views\nviews.try_it(False)\n", default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert calls == {"template": "T {}.", "multi_label": True, "rare": 0.9}
    # comparison (0.85) is under the rare threshold 0.9, so complaint (0.6) wins
    assert at.metric[-1].value == "complaint"
