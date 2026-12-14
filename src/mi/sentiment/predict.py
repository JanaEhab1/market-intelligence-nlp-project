"""Predict the sentiment of every review and write the hand-off file.

Input : data/processed/clean.csv (all 146,675 reviews)
        models/sentiment_bilstm.pt (trained by python -m mi.sentiment.lstm)
Output: results/sentiment_predictions.csv with the columns
        RESULT_FILES["sentiment"]: review_id, model, sentiment, confidence
Run   : python -m mi.sentiment.predict
"""
import argparse

import pandas as pd

from mi.common.config import path
from mi.common.schemas import RESULT_FILES, SENTIMENT_LABELS
from mi.sentiment import lstm

# Saved models that can make the predictions; more can be added (e.g. the HMM).
MODELS = {"bilstm": (lstm.load, "sentiment_bilstm.pt", lstm.TEXT_COL)}


def predict_all(df: pd.DataFrame, model_name: str = "bilstm") -> pd.DataFrame:
    load, file, text_col = MODELS[model_name]
    model = load(path("models_dir") / file)
    labels, confidences = lstm.predict(model, df[text_col].fillna(""))
    columns = RESULT_FILES["sentiment"][1]
    out = pd.DataFrame({"review_id": df["review_id"], "model": model_name,
                        "sentiment": labels,
                        "confidence": pd.Series(confidences, dtype="float64").round(4).values})
    return out[columns]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write results/sentiment_predictions.csv.")
    parser.add_argument("--model", choices=sorted(MODELS), default="bilstm")
    args = parser.parse_args()

    clean = pd.read_csv(path("processed_dir") / "clean.csv")
    preds = predict_all(clean, args.model)

    # Checks before handing the file to the team.
    assert len(preds) == len(clean) and preds.review_id.is_unique
    assert set(preds.sentiment) <= set(SENTIMENT_LABELS)

    out = path("results_dir") / RESULT_FILES["sentiment"][0]
    out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out, index=False)
    print(f"wrote {len(preds):,} predictions to {out}")
    print(preds.sentiment.value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
