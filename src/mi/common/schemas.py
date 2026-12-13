"""The data and hand-off contracts from CONTRACT.md, in code.

Every module reads and writes exactly these columns. Changing anything here
needs a PR approved by the whole team, because it breaks the other modules.
"""

# data/processed/{clean,train,test}.csv and data/sample/sample.csv
PROCESSED_COLUMNS = [
    "review_id",        # int, unique, stable across all files
    "product_name",     # str
    "brand",            # str, normalised (stripped, title case)
    "price",            # float, may be empty
    "rating",           # int 1..5
    "review_text",      # str, original text
    "review_clean",     # str, lower-cased / cleaned text for models
    "sentiment_label",  # "negative" | "neutral" | "positive"
]

SENTIMENT_LABELS = ["negative", "neutral", "positive"]

# results/ files: the only way modules pass outputs to each other
RESULT_FILES = {
    "sentiment": ("sentiment_predictions.csv", ["review_id", "model", "sentiment", "confidence"]),
    "topics": ("topics.csv", ["review_id", "topic_id", "topic_label"]),
    "topic_info": ("topic_info.csv", ["topic_id", "topic_label", "top_words", "size"]),
    "keywords": ("keywords.json", None),  # {"<brand>": {"positive": [[kw, score], ...], "negative": [...]}}
    "intent": ("intent_predictions.csv", ["review_id", "intent", "confidence"]),
    "competitors": ("competitor_summary.csv", ["brand", "n_reviews", "pct_positive", "pct_negative", "avg_rating", "top_pain_points"]),
}

INTENT_LABELS = ["complaint", "praise", "question", "purchase_intent", "other"]

# Each module also writes results/metrics_<module>.json, for example:
# {"model": "bilstm", "accuracy": 0.0, "macro_f1": 0.0,
#  "per_class": {...}, "confusion_matrix": [[...]], "labels": [...]}
