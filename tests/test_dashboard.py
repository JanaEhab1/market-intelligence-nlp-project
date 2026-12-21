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


def test_try_it_zero_shot_uses_saved_settings(monkeypatch, tmp_path):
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
    monkeypatch.setattr(views, "path", lambda key: tmp_path)  # no sentiment model runs here

    at = AppTest.from_string("from mi.dashboard import views\nviews.try_it(False)\n", default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert calls == {"template": "T {}.", "multi_label": True, "rare": 0.9}
    # comparison (0.85) is under the rare threshold 0.9, so complaint (0.6) wins
    assert at.metric[-1].value == "complaint"

    # choosing another sentiment model reruns the page but keeps the intent result
    at.selectbox[0].select("hmm").run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.metric[-1].label == "Intent" and at.metric[-1].value == "complaint"
    # an edited review has no intent result until the model is run again
    at.text_area[0].set_value("Gift for my dad.").run()
    assert "Intent" not in [m.label for m in at.metric]


def test_try_it_lists_every_model_without_any_model_file(monkeypatch, tmp_path):
    """All models can be picked; without a trained file each gives a note, and no model code runs."""
    from mi.dashboard import views

    def must_not_run(*_):
        raise AssertionError("a model was run")

    monkeypatch.setattr(views, "path", lambda key: tmp_path)
    monkeypatch.setattr(views, "_sentiment_module", must_not_run)
    monkeypatch.setattr(views, "_sentiment_model", must_not_run)
    at = AppTest.from_string("from mi.dashboard import views\nviews.try_it(False)\n", default_timeout=60).run()
    assert [len(s.options) for s in at.selectbox] == [4, 1, 1]  # sentiment, intent, topic
    for name in views.SENTIMENT_MODELS:
        at.selectbox[0].select(name).run()
        assert not at.exception, [e.value for e in at.exception]
        assert views.SENTIMENT_FILES[name] in at.info[0].value
        assert len(at.info) == 1 and not at.metric  # no topic note before its button is clicked
    at.button[1].click().run()
    assert at.button[1].label == "Run topic model"
    assert "Not available live" in at.info[1].value and not at.metric


TINY = pd.DataFrame({
    "review_clean": ["great phone love it", "terrible phone broke fast", "okay phone nothing special"] * 20,
    "sentiment_label": ["positive", "negative", "neutral"] * 20})


def _tiny_model(name, module):
    if name == "hmm":
        return module.train(TINY, vocab_size=15, n_iter=2, verbose=False)
    return module.train(TINY, TINY, epochs=1)


@pytest.mark.parametrize("name", ["rnn", "bilstm", "gru", "hmm"])
def test_try_it_runs_the_chosen_sentiment_model(monkeypatch, tmp_path, name):
    """Without its file a model gives a note; with it, the page shows that model's own prediction."""
    from mi.dashboard import views

    monkeypatch.setattr(views, "path", lambda key: tmp_path)
    page = "from mi.dashboard import views\nviews.try_it(False)\n"
    at = AppTest.from_string(page, default_timeout=60).run()
    at.selectbox[0].select(name).run()
    assert views.SENTIMENT_FILES[name] in at.info[0].value

    module = views._sentiment_module(name)
    file = tmp_path / views.SENTIMENT_FILES[name]
    module.save(_tiny_model(name, module), file)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.metric[0].value == module.predict(module.load(file), [at.text_area[0].value])[0][0]

