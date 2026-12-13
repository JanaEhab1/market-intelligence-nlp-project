"""Config loader and project paths, so nobody hard-codes paths."""
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """Absolute path for a key under `paths:` in config.yaml, e.g. path("results_dir")."""
    return ROOT / load_config()["paths"][key]
