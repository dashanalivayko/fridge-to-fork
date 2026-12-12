"""Download the Roboflow detection datasets into data/raw/ (YOLO format). Key: ROBOFLOW_API_KEY in .env.

Versions are the ones used in notebooks 06*; see data/README.md.
Run from the repo root: python scripts/download_datasets.py
"""
import os
import shutil
from pathlib import Path

from roboflow import Roboflow

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

DATASETS = {   # folder in data/raw: (workspace, project, version)
    "detection":               ("smartpantry", "ingredients_detection-shwnt", 2),
    "aicook":                  ("karel-cornelis-q2qqg", "aicook-lcv4d", 4),
    "food_in_fridge":          ("tk-matima-unqyz", "food-in-fridge-2slx4", 1),
    "fridge_contents_v2a":     ("recipe-recomendation-app", "fridge-contence-recogniction", 7),
    "fridge_object_detection": ("computer-vision-flc0t", "fridge-object-detection-ekeza", 4),
    "fridge_objects":          ("fooddetection-essdj", "fridge-objects", 12),
    "fridge_products":         ("detection-bvgyz", "fridge-products", 4),
    "food_ingredients":        ("food-recipe-ingredient-images-0gnku", "food-ingredients-dataset", None),  # latest
    # raw ingredients on tables / boards: added for the table domain (v6)
    "nutrilens":               ("nutrilens-qvsz6", "food-ingredients-detection-nxe34", 2),   # v3 = v2 + 3x augmented copies
    "ingredients_20":          ("my-workspace-idgwe", "food-ingredients-2alny", 5),
    # second search (v7): home tables with several raw ingredients + more fridges
    "savor_ingredients":       ("savorgh-h5nhn", "ingredients-detection-oe2q7", 1),       # home tables, 64 cls
    "ingredient_v2":           ("kai-zryab", "ingredient-detection-v2-byj1z", 1),         # counters/tables, 16 cls
    "fridge_indian":           ("ai-project-pji0a", "ingredient-detection-5uzov", 6),     # fridges, 26 cls
    "fridge_food_det":         ("objectdetectionlearning-4empo", "fridgefooddetection-cxnl3", 1),  # fridges, 39 cls
}


def api_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("ROBOFLOW_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("ROBOFLOW_API_KEY not found in .env")


def main():
    rf = Roboflow(api_key=api_key())
    for folder, (ws, proj, ver) in DATASETS.items():
        dst = RAW / folder
        if (dst / "data.yaml").exists():
            print(f"{folder}: already there, skipping")
            continue
        project = rf.workspace(ws).project(proj)
        if ver is None:
            ver = max(int(v.version) for v in project.versions())
        print(f"{folder}: {ws}/{proj} v{ver}")
        if dst.exists():
            shutil.rmtree(dst)
        project.version(ver).download("yolov11", location=str(dst), overwrite=True)
        n = {s: len(list((dst / s / "images").glob("*"))) for s in ("train", "valid", "test") if (dst / s).exists()}
        print(f"   -> {n}")


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
