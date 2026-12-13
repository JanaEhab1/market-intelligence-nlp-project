"""Fine-tuned DistilBERT sentiment classifier. Owner: Jana.

Input : data/processed/train.csv, test.csv (column review_text -> sentiment_label)
Output: models/sentiment_distilbert/
        results/metrics_sentiment_distilbert.json
        results/sentiment_predictions.csv  -> columns in mi.common.schemas.RESULT_FILES["sentiment"]
          (predictions for ALL of clean.csv: the competitor analysis needs every review)
Run   : python -m mi.sentiment.transformer
Tip   : train on Google Colab GPU; a subset (e.g. 50k train rows) is fine.
"""

MODEL_NAME = "distilbert-base-uncased"


def train(train_df, test_df, epochs: int = 2):
    raise NotImplementedError


def predict(model_dir, texts) -> tuple[list[str], list[float]]:
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
