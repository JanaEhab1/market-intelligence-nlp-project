"""Write data/sample/sample.csv: a small, real, stratified slice of clean.csv.

Run once after `python -m mi.data.preprocess`, then commit the sample so
everyone can develop and test without the full dataset.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from mi.common import load_config, path  # noqa: E402


def main() -> None:
    clean = path("processed_dir") / "clean.csv"
    if not clean.exists():
        raise SystemExit("Run `python -m mi.data.preprocess` first.")
    df = pd.read_csv(clean)
    n = load_config()["sample"]["n_rows"]
    seed = load_config()["split"]["random_seed"]
    per_class = n // df["sentiment_label"].nunique()
    sample = (
        df.groupby("sentiment_label", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), per_class), random_state=seed))
        .sort_values("review_id")
    )
    out = path("sample_file")
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)
    print(f"Wrote {len(sample)} rows to {out}")


if __name__ == "__main__":
    main()
