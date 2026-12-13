"""Intent classification (labels: mi.common.schemas.INTENT_LABELS). Owner: Habiba.

The dataset has no intent labels, so:
  1. Hand-label ~300 reviews -> data/sample/intent_labeled.csv (review_id, intent). Commit it.
  2. Zero-shot transformer (e.g. facebook/bart-large-mnli) on all reviews.
  3. Evaluate zero-shot on the 300 hand labels (accuracy + confusion matrix).
Output: results/intent_predictions.csv -> columns in RESULT_FILES["intent"]
        results/metrics_intent_zeroshot.json
Run   : python -m mi.intent.classify
"""

ZERO_SHOT_MODEL = "facebook/bart-large-mnli"


def classify(texts) -> tuple[list[str], list[float]]:
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
