"""Tests for Nada's intent module."""
import pandas as pd

from mi.common import path
from mi.common.schemas import ASPECT_LABELS, INTENT_LABELS, N_HAND_LABELS
from mi.intent.label_sheet import pick_ids


def test_label_sets_agreed():
    assert INTENT_LABELS == ["complaint", "praise", "suggestion", "comparison", "other"]
    assert len(set(ASPECT_LABELS)) == len(ASPECT_LABELS) and "other" in ASPECT_LABELS


def test_pick_ids_is_reproducible_and_from_sample():
    sample = pd.read_csv(path("sample_file"))
    ids = pick_ids(sample)
    assert len(ids) == len(set(ids)) == N_HAND_LABELS
    assert set(ids) <= set(sample["review_id"])
    assert ids == pick_ids(sample)  # same seed -> same reviews for Nada and Habiba


def test_committed_ids_match_rule():
    ids_file = path("sample_file").parent / "label_ids_250.csv"
    if ids_file.exists():
        committed = pd.read_csv(ids_file)["review_id"].tolist()
        assert committed == pick_ids(pd.read_csv(path("sample_file")))


# ---------------------------------------------------------- zero-shot (no download)
from mi.intent import classify as zs  # noqa: E402


def fake_pipe(texts, candidate_labels, hypothesis_template, multi_label, batch_size):
    """Stands in for the HF pipeline: 'bad' -> complaint, 'love' -> praise, else all equal.
    multi_label=False: the scores sum to 1 (softmax); True: each intent scored on its own."""
    out = []
    for text in texts:
        complaint, praise = zs.DESCRIPTIONS["complaint"], zs.DESCRIPTIONS["praise"]
        if "bad" in text:
            scores = {complaint: 0.9}
        elif "love" in text:
            scores = {praise: 0.8}
        else:
            scores = {}
        if multi_label:
            rest = 0.1
        else:
            rest = (1 - sum(scores.values())) / (len(candidate_labels) - len(scores))
        scores = {c: scores.get(c, rest) for c in candidate_labels}
        ranked = sorted(scores, key=scores.get, reverse=True)
        out.append({"sequence": text, "labels": ranked, "scores": [scores[c] for c in ranked]})
    return out


def test_descriptions_cover_every_intent_but_other():
    assert set(zs.DESCRIPTIONS) | {"other"} == set(INTENT_LABELS)


def test_classify_with_threshold():
    labels, conf = zs.classify(["bad battery", "love it", "gift"], template="This review is {}.",
                               threshold=0.4, pipe=fake_pipe)
    assert labels == ["complaint", "praise", "other"]
    assert all(0 <= c <= 1 for c in conf)
    assert all(label in INTENT_LABELS for label in labels)


def test_decide_threshold_zero_never_gives_other():
    labels, _ = zs.decide([{"complaint": 0.3, "praise": 0.3, "suggestion": 0.2, "comparison": 0.2}], 0.0)
    assert labels == ["complaint"]


def test_tune_picks_a_known_setting():
    dev = pd.DataFrame({"review_text": ["bad", "love", "gift", "bad again"],
                        "intent": ["complaint", "praise", "other", "complaint"]})
    best = zs.tune(dev, pipe=fake_pipe)
    assert best["template"] in zs.TEMPLATES and best["threshold"] in zs.THRESHOLDS
    # perfect on the 3 labels present; suggestion/comparison are absent -> F1 0 -> 3/5
    assert abs(best["macro_f1"] - 0.6) < 1e-9
    assert best["threshold"] > 0  # threshold 0 can never predict "other"


def test_rare_threshold_keeps_dominant_intent():
    scores = [{"complaint": 0.6, "praise": 0.1, "suggestion": 0.2, "comparison": 0.85}]
    assert zs.decide(scores, threshold=0.5, rare_threshold=0.9)[0] == ["complaint"]
    assert zs.decide(scores, threshold=0.5, rare_threshold=0.8)[0] == ["comparison"]


def test_rare_threshold_can_lead_to_other():
    # the only strong intent is rare but under its bar; the rest is under the "other" bar
    scores = [{"complaint": 0.2, "praise": 0.1, "suggestion": 0.7, "comparison": 0.1}]
    assert zs.decide(scores, threshold=0.5, rare_threshold=0.9)[0] == ["other"]


def test_tune_returns_a_grid_setting():
    dev = pd.DataFrame({"review_text": ["bad", "love", "gift"], "intent": ["complaint", "praise", "other"]})
    best = zs.tune(dev, pipe=fake_pipe)
    assert best["rare_threshold"] in zs.RARE_THRESHOLDS
    assert 0 <= best["accuracy"] <= 1


def test_v1_settings_file_is_read_as_v1(tmp_path, monkeypatch):
    file = tmp_path / "intent_zeroshot_settings.json"
    file.write_text('{"template": "This review is {}.", "threshold": 0.0}', encoding="utf-8")
    monkeypatch.setattr(zs, "settings_file", lambda: file)
    settings = zs.load_settings()
    assert settings["multi_label"] is False and settings["rare_threshold"] == 0.0


def test_dev_test_split_sizes():
    df = pd.DataFrame({"review_id": range(250), "intent": ["praise"] * 250})
    dev, test = zs.dev_test_split(df)
    assert len(dev) == 50 and len(test) == 200
    assert not set(dev["review_id"]) & set(test["review_id"])
