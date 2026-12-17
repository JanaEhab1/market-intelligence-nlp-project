"""Intent classification (labels: mi.common.schemas.INTENT_LABELS). Owner: Nada.

Model: zero-shot classification with a Transformer trained on natural-language
inference (NLI), facebook/bart-large-mnli. The model never sees our labels.
For each review it scores hypotheses such as "This review is a complaint about
a problem with the phone." and picks the most likely one (Yin et al., 2019).

Each intent is scored on its own (multi_label=True): the model gives the
probability that the review entails that hypothesis, independently of the
others. The review gets the "dominant" intent, like the hand-labelling rule
(CONTRACT.md 3a): suggestion and comparison are rare, so they only win when
their score passes a stricter "rare" threshold; otherwise the stronger of
complaint/praise wins. If no intent passes the "other" threshold -> "other".

Version note (for the report): v1 (17 Dec) scored the four intents with a
softmax (multi_label=False, scores sum to 1) and had no rare threshold. Test
accuracy 0.625, macro-F1 0.313; it never predicted "other" and over-predicted
comparison (17% of all reviews vs ~1% in the hand labels). v2 is this code.

The dataset has no intent labels, so (agreement: CONTRACT.md section 3a):
  1. Hand-label the shared 250 reviews (python -m mi.intent.label_sheet)
     -> data/sample/intent_labeled.csv (review_id, intent). Commit it.
  2. Split the 250 labels into 50 dev and 200 test reviews (seed 42).
  3. On the 50 dev reviews, choose the hypothesis template, the "other"
     threshold and the rare-intent threshold (best dev macro-F1).
  4. Evaluate on the 200 test reviews with evaluate() (accuracy + confusion matrix).
  5. Run the model on all reviews (Colab GPU: notebooks/zeroshot_colab.ipynb).
Output: results/metrics_intent_zeroshot.json, reports/figures/cm_intent_zeroshot.png
        results/intent_zeroshot_settings.json  (chosen template + thresholds)
        results/intent_predictions.csv -> columns in RESULT_FILES["intent"]
Run   : python -m mi.intent.classify --eval          (250 labels; fine on a CPU)
        python -m mi.intent.classify --predict-all   (all reviews; use a GPU)
        python -m mi.intent.classify --eval --predict-all
Cites : Lewis et al. (2020) BART; Williams et al. (2018) MultiNLI;
        Yin, Hay & Roth (2019) zero-shot text classification via entailment;
        Hugging Face model card facebook/bart-large-mnli.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from mi.common import RESULT_FILES, load_config, path
from mi.common.schemas import INTENT_LABELS

ZERO_SHOT_MODEL = "facebook/bart-large-mnli"
OTHER = "other"

# One description per intent; "other" has none: it is chosen by the threshold.
DESCRIPTIONS = {
    "complaint": "a complaint about a problem with the phone",
    "praise": "praise for a good phone",
    "suggestion": "a suggestion for how the phone should be changed or improved",
    "comparison": "mainly a comparison between this phone and a different phone or brand",
}
# Hypothesis wordings tried on the dev set; "{}" is replaced by a description.
TEMPLATES = [
    "This review is {}.",
    "The customer is writing {}.",
    "This text expresses {}.",
]
# Each intent's score is its own entailment probability (0..1), so these are absolute bars.
THRESHOLDS = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9]          # best score below this -> "other"
RARE_INTENTS = ("suggestion", "comparison")
RARE_THRESHOLDS = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95]     # a rare intent needs at least this
MULTI_LABEL = True
DEFAULT_SETTINGS = {"template": TEMPLATES[0], "threshold": 0.5, "rare_threshold": 0.8,
                    "multi_label": MULTI_LABEL}
MAX_CHARS = 1000  # ~200 words, beyond the 95th percentile of review length; keeps it fast
N_DEV = 50

_pipelines: dict = {}


def get_pipeline(model_name: str = ZERO_SHOT_MODEL):
    """Load the Hugging Face zero-shot pipeline once (GPU + half precision if available)."""
    if model_name not in _pipelines:
        import torch
        from transformers import pipeline

        gpu = torch.cuda.is_available()
        _pipelines[model_name] = pipeline("zero-shot-classification", model=model_name,
                                          device=0 if gpu else -1,
                                          dtype=torch.float16 if gpu else torch.float32)
    return _pipelines[model_name]


def score(texts, template: str = DEFAULT_SETTINGS["template"], batch_size: int = 16,
          pipe=None, multi_label: bool = MULTI_LABEL) -> list[dict[str, float]]:
    """For each text, the model's probability for each intent in DESCRIPTIONS.
    multi_label=True: each intent scored on its own (entailment vs contradiction).
    multi_label=False (v1): a softmax over the intents, so the scores sum to 1."""
    pipe = pipe or get_pipeline()
    to_label = {desc: label for label, desc in DESCRIPTIONS.items()}
    texts = [str(t)[:MAX_CHARS] if isinstance(t, str) and t.strip() else "(empty review)" for t in texts]
    outputs = pipe(texts, candidate_labels=list(DESCRIPTIONS.values()), hypothesis_template=template,
                   multi_label=multi_label, batch_size=batch_size)
    if isinstance(outputs, dict):  # a single text gives a dict, not a list
        outputs = [outputs]
    return [{to_label[d]: float(s) for d, s in zip(o["labels"], o["scores"])} for o in outputs]


def decide(scores: list[dict[str, float]], threshold: float,
           rare_threshold: float = 0.0) -> tuple[list[str], list[float]]:
    """The dominant intent per review, or "other" when even the best score is under the threshold.
    Rare intents (suggestion, comparison) only count if their score is >= rare_threshold.
    The confidence is the best score (for "other": how unsure the model was, 1 - best)."""
    labels, confidences = [], []
    for s in scores:
        eligible = {k: v for k, v in s.items() if k not in RARE_INTENTS or v >= rare_threshold}
        best = max(eligible, key=eligible.get)
        if s[best] < threshold:
            labels.append(OTHER)
            confidences.append(1.0 - s[best])
        else:
            labels.append(best)
            confidences.append(s[best])
    return labels, confidences


def classify(texts, template: str | None = None, threshold: float | None = None,
             rare_threshold: float | None = None, batch_size: int = 16,
             pipe=None) -> tuple[list[str], list[float]]:
    """Return (intents, confidences) for each text. Uses the settings chosen on the dev set if saved."""
    settings = load_settings()
    template = settings["template"] if template is None else template
    threshold = settings["threshold"] if threshold is None else threshold
    rare_threshold = settings["rare_threshold"] if rare_threshold is None else rare_threshold
    scores = score(texts, template, batch_size, pipe, multi_label=settings["multi_label"])
    return decide(scores, threshold, rare_threshold)


# ------------------------------------------------------------- settings file
def settings_file():
    return path("results_dir") / "intent_zeroshot_settings.json"


def load_settings() -> dict:
    """The settings chosen on the dev set, or the defaults. A v1 file (no rare threshold,
    softmax scores) is read as v1, so old results stay reproducible."""
    if settings_file().exists():
        saved = json.loads(settings_file().read_text(encoding="utf-8"))
        return {"rare_threshold": 0.0, "multi_label": False, **saved}
    return dict(DEFAULT_SETTINGS)


# ---------------------------------------------------------- hand labels: 250
def load_hand_labels() -> pd.DataFrame:
    """The 250 hand labels joined with the review text from sample.csv."""
    labeled = pd.read_csv(path("sample_file").parent / "intent_labeled.csv")
    labeled["intent"] = labeled["intent"].str.strip().str.lower()
    wrong = sorted(set(labeled["intent"]) - set(INTENT_LABELS))
    if wrong:
        raise ValueError(f"intent_labeled.csv has labels not in INTENT_LABELS: {wrong}")
    sample = pd.read_csv(path("sample_file"))
    return labeled.merge(sample[["review_id", "review_text"]], on="review_id", how="inner")


def dev_test_split(labeled: pd.DataFrame, n_dev: int = N_DEV, seed: int | None = None):
    """Seeded split of the hand labels: n_dev reviews to choose settings, the rest to test."""
    seed = load_config()["split"]["random_seed"] if seed is None else seed
    return train_test_split(labeled, train_size=n_dev, random_state=seed)


def tune(dev: pd.DataFrame, pipe=None) -> dict:
    """Try every template x threshold x rare threshold on the dev reviews; keep the best
    macro-F1 (ties: the best accuracy). The model runs once per template; the thresholds
    only change the decision step."""
    best = {"macro_f1": -1.0, "accuracy": -1.0}
    for template in TEMPLATES:
        scores = score(dev["review_text"], template, pipe=pipe)
        best_here = {"macro_f1": -1.0, "accuracy": -1.0}
        for threshold in THRESHOLDS:
            for rare in RARE_THRESHOLDS:
                pred, _ = decide(scores, threshold, rare)
                f1 = f1_score(dev["intent"], pred, labels=INTENT_LABELS, average="macro", zero_division=0)
                acc = float(np.mean(np.asarray(pred) == dev["intent"].to_numpy()))
                result = {"template": template, "threshold": threshold, "rare_threshold": rare,
                          "macro_f1": float(f1), "accuracy": acc}
                if (f1, acc) > (best_here["macro_f1"], best_here["accuracy"]):
                    best_here = result
        print(f"  dev  template={template!r:30} best: threshold={best_here['threshold']:.2f} "
              f"rare={best_here['rare_threshold']:.2f}  macro-F1={best_here['macro_f1']:.3f} "
              f"accuracy={best_here['accuracy']:.3f}")
        if (best_here["macro_f1"], best_here["accuracy"]) > (best["macro_f1"], best["accuracy"]):
            best = best_here
    return best


def run_eval(pipe=None) -> dict:
    from mi.common.evaluation import evaluate

    labeled = load_hand_labels()
    dev, test = dev_test_split(labeled)
    print(f"hand labels: {len(labeled)} ({len(dev)} dev / {len(test)} test)")
    best = tune(dev, pipe)
    print(f"chosen on dev: {best}")
    settings = {"model": ZERO_SHOT_MODEL, "version": 2, "template": best["template"],
                "threshold": best["threshold"], "rare_threshold": best["rare_threshold"],
                "multi_label": MULTI_LABEL, "dev_macro_f1": best["macro_f1"],
                "dev_accuracy": best["accuracy"], "n_dev": len(dev), "n_test": len(test)}
    settings_file().parent.mkdir(parents=True, exist_ok=True)
    settings_file().write_text(json.dumps(settings, indent=2), encoding="utf-8")

    pred, _ = classify(test["review_text"], settings["template"], settings["threshold"],
                       settings["rare_threshold"], pipe=pipe)
    shares = pd.Series(pred).value_counts(normalize=True).round(3).to_dict()
    print(f"predicted intents on test: {shares}")
    print(f"hand-labelled intents on test: {test['intent'].value_counts(normalize=True).round(3).to_dict()}")
    metrics = evaluate(list(test["intent"]), pred, labels=INTENT_LABELS, module="intent", model="zeroshot")
    print(f"test (n={len(test)}): accuracy {metrics['accuracy']:.3f}, macro-F1 {metrics['macro_f1']:.3f}")
    return metrics


# ------------------------------------------------------------ all reviews
def predict_all(chunk_size: int = 2048, batch_size: int = 32, limit: int | None = None, pipe=None) -> None:
    """Classify every review in clean.csv -> results/intent_predictions.csv.
    Writes chunk by chunk and resumes where it stopped (Colab sessions can disconnect)."""
    file_name, columns = RESULT_FILES["intent"]
    out = path("results_dir") / file_name
    out.parent.mkdir(parents=True, exist_ok=True)
    reviews = pd.read_csv(path("processed_dir") / "clean.csv", usecols=["review_id", "review_text"])
    if limit:
        reviews = reviews.head(limit)

    done = set(pd.read_csv(out, usecols=["review_id"])["review_id"]) if out.exists() else set()
    todo = reviews[~reviews["review_id"].isin(done)]
    print(f"{len(reviews)} reviews, {len(done)} already done, {len(todo)} to go")
    settings = load_settings()
    start = time.time()
    for i in range(0, len(todo), chunk_size):
        chunk = todo.iloc[i:i + chunk_size]
        labels, conf = classify(chunk["review_text"], settings["template"], settings["threshold"],
                                settings["rare_threshold"],
                                batch_size=batch_size, pipe=pipe)
        part = pd.DataFrame({"review_id": chunk["review_id"].to_numpy(), "intent": labels,
                             "confidence": np.round(conf, 4)})[columns]
        part.to_csv(out, mode="a", header=not out.exists(), index=False)
        n = min(i + chunk_size, len(todo))
        rate = n / max(time.time() - start, 1e-9)
        print(f"  {n}/{len(todo)} done, ~{(len(todo) - n) / rate / 60:.0f} min left")
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot intent classification.")
    parser.add_argument("--eval", action="store_true", help="tune on 50 dev labels, evaluate on 200 test")
    parser.add_argument("--predict-all", action="store_true", help="classify every review in clean.csv")
    parser.add_argument("--limit", type=int, default=None, help="with --predict-all: only the first N reviews")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if not (args.eval or args.predict_all):
        args.eval = True
    if args.eval:
        run_eval()
    if args.predict_all:
        predict_all(batch_size=args.batch_size, limit=args.limit)


if __name__ == "__main__":
    main()
