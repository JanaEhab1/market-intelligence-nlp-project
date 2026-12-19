"""Checks that the shared contracts and every module's entry point exist."""
import importlib
import json

from mi.common import RESULT_FILES, load_config, path
from mi.common.evaluation import evaluate

MODULES = [
    "mi.data.preprocess", "mi.sentiment.lstm", "mi.sentiment.rnn", "mi.sentiment.hmm",
    "mi.topics.model", "mi.keywords.extract", "mi.intent.classify",
    "mi.competitors.analysis",
]


def test_modules_import_and_have_main():
    for name in MODULES:
        assert callable(importlib.import_module(name).main), name


def test_config_paths():
    cfg = load_config()
    assert cfg["split"]["random_seed"] == 42
    assert path("results_dir").name == "results"


def test_result_files_are_unique():
    names = [f for f, _ in RESULT_FILES.values()]
    assert len(names) == len(set(names))


def test_evaluate_writes_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr("mi.common.evaluation.path", lambda key: tmp_path / key)
    m = evaluate(["a", "b", "a"], ["a", "b", "b"], labels=["a", "b"], module="t", model="m", plot=False)
    saved = json.loads((tmp_path / "results_dir" / "metrics_t_m.json").read_text())
    assert saved["confusion_matrix"] == [[1, 1], [0, 1]]
    assert abs(m["accuracy"] - 2 / 3) < 1e-9


def test_evaluate_draws_confusion_matrix(tmp_path, monkeypatch):
    monkeypatch.setattr("mi.common.evaluation.path", lambda key: tmp_path / key)
    labels = ["a", "b", "c", "d"]
    evaluate(labels, labels, labels=labels, module="t", model="m")
    assert (tmp_path / "figures_dir" / "cm_t_m.png").stat().st_size > 0
