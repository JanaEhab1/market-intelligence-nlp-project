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

# Labelling agreement between Nada (intent) and Habiba (aspects): CONTRACT.md section 3a.
# One label per review: the dominant one.
INTENT_LABELS = [
    "complaint",   # reports a problem, defect or disappointment
    "praise",      # mainly says what is good about the phone
    "suggestion",  # wishes for or recommends a missing feature / change
    "comparison",  # mainly compares with another phone or brand
    "other",       # none of the above (shipping note, off-topic, too short)
]

ASPECT_LABELS = [
    "battery",          # battery life, charging
    "camera",           # photos, video, front/back camera
    "screen",           # display, touch, size, brightness
    "price",            # value for money, cost
    "performance",      # speed, lag, apps, software, memory
    "delivery_seller",  # shipping, packaging, seller, refurbished/used condition
    "durability",       # breaks, stops working, build quality over time
    "other",            # no single aspect dominates / none of the above
]

# The 250 reviews both Nada and Habiba hand-label (same review_ids):
# sample.csv.sample(n=250, random_state=42), saved in data/sample/label_ids_250.csv
N_HAND_LABELS = 250

# Each module also writes results/metrics_<module>.json, for example:
# {"model": "bilstm", "accuracy": 0.0, "macro_f1": 0.0,
#  "per_class": {...}, "confusion_matrix": [[...]], "labels": [...]}
