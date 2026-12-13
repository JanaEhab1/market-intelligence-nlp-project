"""Download the Amazon Unlocked Mobile Phones reviews from Kaggle into data/raw/.

One-time setup (each team member), with the project's .venv activated.
Easiest: log in through the browser (no token file to manage):
    kaggle auth login
Or, on kaggle.com -> profile picture -> Settings -> API:
  A) "Generate New Token" (text starting with KGAT_):
     save only that text in  C:\\Users\\<you>\\.kaggle\\access_token
  B) Legacy API key (downloads kaggle.json):
     move it to  C:\\Users\\<you>\\.kaggle\\kaggle.json   (Mac/Linux: ~/.kaggle/)
Never commit a token.
Then run from the repo root:
    python scripts/download_data.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mi.common import load_config, path  # noqa: E402


def main() -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
    except (Exception, SystemExit) as e:  # the kaggle package exits when it finds no credentials
        print(__doc__)
        raise SystemExit(f"Kaggle login failed: {e}") from None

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
