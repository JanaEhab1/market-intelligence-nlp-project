"""Pick the 250 reviews that Nada and Habiba both hand-label. Owner: Nada.

Agreement (CONTRACT.md section 3a): both of us label the SAME 250 reviews,
drawn from data/sample/sample.csv with the project seed, so intent and aspect
labels can later be cross-tabulated (e.g. complaints about the battery).

Output: data/sample/label_ids_250.csv   (review_id)  -> committed, shared by both
        data/sample/intent_to_label.csv (review_id, brand, rating, review_text, intent)
        -> Nada fills the empty intent column, then saves the two columns
           review_id,intent as data/sample/intent_labeled.csv
Run   : python -m mi.intent.label_sheet
"""
import pandas as pd

from mi.common import load_config, path
from mi.common.schemas import N_HAND_LABELS


def pick_ids(sample: pd.DataFrame, n: int = N_HAND_LABELS, seed: int | None = None) -> list[int]:
    """The review_ids to hand-label: a seeded random draw, sorted for easy reading."""
    if seed is None:
        seed = load_config()["split"]["random_seed"]
    chosen = sample.sample(n=n, random_state=seed)
    return sorted(int(i) for i in chosen["review_id"])


def main() -> None:
    sample_file = path("sample_file")
    sample = pd.read_csv(sample_file)
    ids = pick_ids(sample)

    out_dir = sample_file.parent
    pd.DataFrame({"review_id": ids}).to_csv(out_dir / "label_ids_250.csv", index=False)

    sheet = sample[sample["review_id"].isin(ids)].sort_values("review_id")
    sheet = sheet[["review_id", "brand", "rating", "review_text"]].assign(intent="")
    sheet_path = out_dir / "intent_to_label.csv"
    if sheet_path.exists():
        print(f"{sheet_path} already exists, not overwriting it (it may hold your labels).")
    else:
        sheet.to_csv(sheet_path, index=False)
        print(f"Wrote {len(sheet)} rows to {sheet_path}")
    print(f"Wrote {len(ids)} ids to {out_dir / 'label_ids_250.csv'}")


if __name__ == "__main__":
    main()
