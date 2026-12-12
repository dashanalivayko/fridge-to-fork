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

DETECTOR_PATH = _path("DETECTOR_PATH", ROOT / "runs" / "small_fridge_v7" / "weights" / "best.pt")   # table, 06j
# Fridge mode: YOLO11m on the same data (06k) is better on fridges (Open Images 0.48 -> 0.55, v2a 0.40 -> 0.45 AP50)
# but worse on the table photos, so each mode gets its own model (reports/medium_v7_*.csv).
DETECTOR_PATH_FRIDGE = _path("DETECTOR_PATH_FRIDGE", ROOT / "runs" / "medium_fridge_v7" / "weights" / "best.pt")
# Confidence thresholds, list-level F1 (reports/threshold_v7.csv, reports/table_tiles.csv).
# Fridge: v7 peaks at 0.20-0.30 on fif / oi / v2a / fi; no tiles (they add extra items on fridge shelves).
# Table: 24 stock table photos with hand-made presence labels. Full photo at 0.20 plus four 60% crops at 0.40:
# F1 0.50 -> 0.61, recall 0.35 -> 0.48, ~0.7 extra product per photo.
CONF_FRIDGE = float(os.environ.get("DETECTOR_CONF_FRIDGE", 0.20))
CONF_TABLE = float(os.environ.get("DETECTOR_CONF_TABLE", 0.20))
_tile = os.environ.get("DETECTOR_TILE_CONF_TABLE", "0.40")
TILE_CONF_TABLE = None if _tile.lower() in ("", "off", "none") else float(_tile)
IMGSZ = 640

DEVICE = os.environ.get("DEVICE", "cuda")
LLM_ENABLED = os.environ.get("LLM_ENABLED", "1") == "1"
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",")
