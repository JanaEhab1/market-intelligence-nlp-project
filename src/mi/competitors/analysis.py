"""Competitor analysis: joins every module's results by review_id. Owner: Habiba.

Input : data/processed/clean.csv
        results/sentiment_predictions.csv, topics.csv, intent_predictions.csv, keywords.json
Output: results/competitor_summary.csv -> columns in RESULT_FILES["competitors"]
        reports/figures/competitors_*.png
Questions it answers:
  - share of positive/negative reviews per brand
  - top pain points per brand (negative reviews x topics)
  - what each brand wins/loses on vs the others (topic sentiment per brand)
  - opportunities: topics with many complaints across ALL brands
Run   : python -m mi.competitors.analysis
Until the real results exist, develop with mock files built from data/sample/sample.csv.
"""


def load_joined():
    raise NotImplementedError


def brand_summary(joined):
    raise NotImplementedError


def pain_points(joined, brand: str, k: int = 5):
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
