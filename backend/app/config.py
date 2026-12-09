"""Settings from environment variables; defaults work when the API is started from the repo."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default))


DATA_DIR = _path("DATA_DIR", ROOT / "data" / "processed")
RECIPES_PKL = DATA_DIR / "recipes.pkl"
STAPLES_JSON = DATA_DIR / "staples.json"
EMBEDDINGS = DATA_DIR / "recipe_emb_bge_m3.npy"
SUBSTITUTES = DATA_DIR / "substitutes.json"          # notebooks/10_substitutions.ipynb

DETECTOR_PATH = _path("DETECTOR_PATH", ROOT / "runs" / "small_fridge_v4" / "weights" / "best.pt")
# Confidence thresholds. Fridge: best list-level F1 in notebooks/08 (picked for small_fridge_v3, kept for v4, see 06f).
# Table: provisional until the own-photos notebook picks it.
CONF_FRIDGE = float(os.environ.get("DETECTOR_CONF_FRIDGE", 0.15))
CONF_TABLE = float(os.environ.get("DETECTOR_CONF_TABLE", 0.30))
IMGSZ = 640

DEVICE = os.environ.get("DEVICE", "cuda")
LLM_ENABLED = os.environ.get("LLM_ENABLED", "1") == "1"
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",")
