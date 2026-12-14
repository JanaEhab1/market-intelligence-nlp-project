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
