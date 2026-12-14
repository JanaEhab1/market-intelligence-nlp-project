"""What customers like and dislike about each brand, as short keyword phrases.

Input : data/processed/clean.csv (review_clean, brand, sentiment_label from the stars)
Output: results/keywords.json
        {"<brand>": {"positive": [["easy setup", 0.12], ...], "negative": [...]}}
Run   : python -m mi.keywords.extract

Method (the KeyBERT idea, Grootendorst 2020, with Sentence-BERT embeddings,
Reimers & Gurevych 2019, model "all-MiniLM-L6-v2"):
  1. For one brand, take up to 2,000 positive and 2,000 negative reviews
     (English only: the few Spanish reviews are skipped).
  2. Turn every review into a vector that captures its meaning, and average
     them: one vector for "the positive reviews" and one for "the negative".
  3. Candidate phrases: words and 2-word phrases that appear in several of the
     reviews, without stop words, brand names or words like "phone".
  4. Score each candidate by how close its meaning is to its own side and how
     far from the other side. Plain closeness picked general phone words
     ("galaxy", "verizon") for both sides; the difference keeps what is
     specific to praise or to complaints.
  5. Pick the top 15 with MMR (maximal marginal relevance), which skips
     phrases that mean almost the same as one already picked.
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from mi.common.config import load_config, path
from mi.common.schemas import RESULT_FILES

EMBED_MODEL = "all-MiniLM-L6-v2"
MAX_REVIEWS = 2000  # per brand and sentiment, to keep it fast
SIDES = ("positive", "negative")

# Words that say nothing about why a review is good or bad.
EXTRA_STOP = {
    "phone", "phones", "cell", "cellphone", "smartphone", "mobile", "product", "item",
    "amazon", "bought", "buy", "purchase", "purchased", "got", "use", "used", "just",
    "really", "personally", "supposed", "happens", "definitely", "imo", "couple",
    "didnt", "dont", "doesnt", "did", "does", "tried", "ago",
    # what is left of "won't", "wasn't", "I'm" ... once the apostrophe is gone
    "wont", "weren", "wasn", "isn", "aren", "didn", "doesn", "don", "couldn", "wouldn",
    "shouldn", "hasn", "haven", "hadn", "cant", "im", "ive", "ll", "ve", "re",
    # filler words that showed up in the first run
    "happen", "happened", "happening", "unless", "try", "probably", "sure", "sooner",
    "certainly", "totally", "absolutely", "overall",
}

# A few reviews are in Spanish; they would add phrases like "saludos desde".
SPANISH_WORDS = {"de", "que", "el", "la", "es", "muy", "y", "en", "los", "las", "con", "para",
                 "por", "una", "un", "lo", "pero", "mi", "se", "del", "al", "bien", "excelente",
                 "bueno", "producto", "equipo", "telefono", "llego", "recomendado"}
ENGLISH_WORDS = {"the", "and", "is", "it", "to", "a", "i", "this", "for", "of", "my", "was",
                 "with", "but", "not", "very", "good", "great", "phone", "in", "on", "you"}


def is_english(text: str) -> bool:
    """Rough check: keep a review unless Spanish words clearly outnumber English ones."""
    words = text.split()
    spanish = sum(w in SPANISH_WORDS for w in words)
    english = sum(w in ENGLISH_WORDS for w in words)
    return not (spanish >= 2 and spanish > english)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def candidates(texts: list[str], stop_words: set[str]) -> list[str]:
    """1- and 2-word phrases that appear in several reviews."""
    min_df = max(3, len(texts) // 400)
    try:
        cv = CountVectorizer(ngram_range=(1, 2), stop_words=sorted(stop_words), min_df=min_df)
        cv.fit(texts)
    except ValueError:  # no phrase is frequent enough
        return []
    return list(cv.get_feature_names_out())


def top_keywords(texts, other_texts, embed, k: int = 15, stop_words: set[str] = frozenset(),
                 diversity: float = 0.3) -> list[tuple[str, float]]:
    """Top k phrases that describe `texts` and not `other_texts`.

    `embed(list_of_str)` must return one unit-length vector per string.
    """
    texts, other_texts = list(texts), list(other_texts)
    cands = candidates(texts, set(ENGLISH_STOP_WORDS) | EXTRA_STOP | set(stop_words))
    if not cands or not other_texts:
        return []
    here = _unit(embed(texts).mean(axis=0))
    there = _unit(embed(other_texts).mean(axis=0))
    cand_vecs = embed(cands)
    score = cand_vecs @ here - cand_vecs @ there

    chosen = [int(score.argmax())]
    while len(chosen) < min(k, len(cands)):
        rest = np.array([i for i in range(len(cands)) if i not in chosen])
        redundancy = (cand_vecs[rest] @ cand_vecs[chosen].T).max(axis=1)
        mmr = (1 - diversity) * score[rest] - diversity * redundancy
        chosen.append(int(rest[mmr.argmax()]))
    return [(cands[i], round(float(score[i]), 4)) for i in chosen]


def make_embedder(model_name: str = EMBED_MODEL):
    """Sentence-BERT embedder with a cache, since many phrases repeat across brands."""
    from sentence_transformers import SentenceTransformer

    model, cache = SentenceTransformer(model_name), {}

    def embed(strings: list[str]) -> np.ndarray:
        new = [s for s in dict.fromkeys(strings) if s not in cache]
        if new:
            vecs = model.encode(new, batch_size=128, normalize_embeddings=True)
            cache.update(zip(new, vecs))
        return np.array([cache[s] for s in strings])

    return embed


def keywords_per_brand(df: pd.DataFrame, embed, k: int = 15, seed: int = 42) -> dict:
    brand_words = {w for b in df["brand"].unique() for w in b.lower().split()}
    df = df[df["review_clean"].fillna("").map(is_english)]
    result = {}
    for brand, rows in sorted(df.groupby("brand")):
        texts = {}
        for side in SIDES:
            part = rows[rows["sentiment_label"] == side]
            part = part.sample(min(MAX_REVIEWS, len(part)), random_state=seed)
            texts[side] = part["review_clean"].fillna("").tolist()
        result[brand] = {
            side: [list(kw) for kw in top_keywords(texts[side], texts[other], embed, k, brand_words)]
            for side, other in [SIDES, SIDES[::-1]]
        }
        print(f"{brand}: + {[kw for kw, _ in result[brand]['positive'][:5]]}"
              f"  - {[kw for kw, _ in result[brand]['negative'][:5]]}")
    return result


def main() -> None:
    df = pd.read_csv(path("processed_dir") / "clean.csv")
    result = keywords_per_brand(df, make_embedder(), seed=load_config()["split"]["random_seed"])
    out = path("results_dir") / RESULT_FILES["keywords"][0]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"wrote keywords for {len(result)} brands to {out}")


if __name__ == "__main__":
    main()
