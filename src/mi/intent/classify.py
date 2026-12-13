"""Intent classification (labels: mi.common.schemas.INTENT_LABELS). Owner: Nada.

The dataset has no intent labels, so:
  1. Hand-label 250 reviews from data/sample/sample.csv
     -> data/sample/intent_labeled.csv (review_id, intent). Commit it.
  2. Baseline: TF-IDF + Logistic Regression trained on the hand labels (5-fold cross-validation).
  3. Main model: zero-shot transformer (e.g. facebook/bart-large-mnli), no training needed.
  4. Evaluate both on the 250 hand labels (accuracy + confusion matrix) and compare.
  5. Run the better model on all reviews.
Output: results/intent_predictions.csv -> columns in RESULT_FILES["intent"]
        results/metrics_intent_tfidf.json, results/metrics_intent_zeroshot.json
Run   : python -m mi.intent.classify
"""

ZERO_SHOT_MODEL = "facebook/bart-large-mnli"


def classify(texts) -> tuple[list[str], list[float]]:
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
