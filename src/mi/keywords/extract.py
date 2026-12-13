"""Keywords with KeyBERT (TF-IDF as baseline). Owner: Habiba.

Input : data/processed/clean.csv
Output: results/keywords.json
        {"<brand>": {"positive": [["long battery", 0.61], ...], "negative": [...]}}
Run   : python -m mi.keywords.extract
"""


def top_keywords(texts, k: int = 15) -> list[tuple[str, float]]:
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
