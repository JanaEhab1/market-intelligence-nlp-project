"""Download the Amazon Unlocked Mobile Phones reviews from Kaggle into data/raw/.

One-time setup (each team member):
  1. kaggle.com -> your profile picture -> Settings -> API -> "Create New Token".
  2. Move the downloaded kaggle.json to  C:\\Users\\<you>\\.kaggle\\kaggle.json
     (Mac/Linux: ~/.kaggle/kaggle.json). Never commit this file.
Then run from the repo root:
  python scripts/download_data.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mi.common import load_config, path  # noqa: E402


def main() -> None:
    token = Path.home() / ".kaggle" / "kaggle.json"
    if not token.exists():
        print(__doc__)
        raise SystemExit(f"Kaggle token not found at {token}")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    slug = load_config()["dataset"]["kaggle_slug"]
    raw_dir = path("raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {slug} -> {raw_dir}")
    api.dataset_download_files(slug, path=str(raw_dir), unzip=True)

    for f in sorted(raw_dir.iterdir()):
        if f.name != ".gitkeep":
            print(f"  {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")
    if not path("raw_file").exists():
        print(f"WARNING: expected {path('raw_file').name}; update paths.raw_file in configs/config.yaml")


if __name__ == "__main__":
    main()
