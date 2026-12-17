"""Hand-labelling sheet for the 250 aspect reviews. Owner: Habiba.

Agreement (CONTRACT.md section 3a): Habiba labels the same 250 reviews as Nada
(ids in data/sample/label_ids_250.csv) with ONE aspect each, the dominant one.
The allowed aspects are ASPECT_LABELS in mi.common.schemas.

Two steps:
  1. python -m mi.topics.label_sheet
       writes data/sample/aspects_to_label.csv
       (review_id, brand, rating, review_text, aspect) with an empty aspect
       column. Fill it in (Excel / VS Code). Re-running never overwrites it.
  2. python -m mi.topics.label_sheet --finalize
       checks the sheet (all 250 ids, no blanks, only allowed aspects) and
       saves the two columns review_id,aspect to data/sample/aspects_labeled.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from mi.common import path
from mi.common.schemas import ASPECT_LABELS, N_HAND_LABELS

SHEET_NAME = "aspects_to_label.csv"
LABELED_NAME = "aspects_labeled.csv"
IDS_NAME = "label_ids_250.csv"


def make_sheet(sample: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    """Rows of sample.csv for the chosen ids, with an empty aspect column."""
    rows = sample[sample["review_id"].isin(ids)].sort_values("review_id")
    rows = rows[["review_id", "brand", "rating", "review_text"]].copy()
    rows["aspect"] = ""
    return rows.reset_index(drop=True)


def check_labels(labels: pd.DataFrame, ids: list[int]) -> list[str]:
    """Problems with a filled sheet; an empty list means it is ready."""
    problems = []
    got = set(labels["review_id"].astype(int))
    expected = set(ids)
    if got != expected:
        missing, extra = sorted(expected - got), sorted(got - expected)
        if missing:
            problems.append(f"{len(missing)} ids missing, e.g. {missing[:5]}")
        if extra:
            problems.append(f"{len(extra)} ids not in {IDS_NAME}, e.g. {extra[:5]}")
    if labels["review_id"].duplicated().any():
        problems.append("some review_ids appear more than once")

    aspect = labels["aspect"].fillna("").astype(str).str.strip()
    blank = labels.loc[aspect == "", "review_id"].tolist()
    if blank:
        problems.append(f"{len(blank)} reviews have no aspect yet, e.g. {blank[:5]}")
    wrong = labels.loc[(aspect != "") & ~aspect.isin(ASPECT_LABELS), ["review_id", "aspect"]]
    for rid, value in wrong.head(10).itertuples(index=False):
        problems.append(f"review {rid}: '{value}' is not one of {ASPECT_LABELS}")
    return problems


def finalize(sheet: pd.DataFrame, ids: list[int]) -> pd.DataFrame:
    """The two committed columns, review_id and aspect, after checking."""
    problems = check_labels(sheet, ids)
    if problems:
        raise ValueError("The sheet is not ready:\n  - " + "\n  - ".join(problems))
    out = sheet[["review_id", "aspect"]].copy()
    out["review_id"] = out["review_id"].astype(int)
    out["aspect"] = out["aspect"].astype(str).str.strip()
    return out.sort_values("review_id").reset_index(drop=True)


def _load_ids(folder: Path) -> list[int]:
    ids = pd.read_csv(folder / IDS_NAME)["review_id"].astype(int).tolist()
    if len(ids) != N_HAND_LABELS:
        raise ValueError(f"{IDS_NAME} has {len(ids)} ids, expected {N_HAND_LABELS}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--finalize", action="store_true",
                        help="check the filled sheet and write aspects_labeled.csv")
    args = parser.parse_args()

    folder = path("sample_file").parent
    ids = _load_ids(folder)
    sheet_path = folder / SHEET_NAME

    if args.finalize:
        labeled = finalize(pd.read_csv(sheet_path), ids)
        labeled.to_csv(folder / LABELED_NAME, index=False)
        print(f"Wrote {len(labeled)} labels to {folder / LABELED_NAME}")
        print(labeled["aspect"].value_counts().to_string())
        return

    if sheet_path.exists():
        print(f"{sheet_path} already exists, not overwriting it (it may hold your labels).")
        return
    sheet = make_sheet(pd.read_csv(path("sample_file")), ids)
    sheet.to_csv(sheet_path, index=False)
    print(f"Wrote {len(sheet)} rows to {sheet_path}. Fill the aspect column with one of:")
    print("  " + ", ".join(ASPECT_LABELS))


if __name__ == "__main__":
    main()
