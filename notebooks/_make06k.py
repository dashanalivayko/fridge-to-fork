"""Generates 06k_medium_v7.ipynb: the same v7 data mix (fridge_v7.yaml, 06j), but a larger model, YOLO11m from COCO
weights, trained like small_fridge_v5 (06h). Compares small_fridge_v7 vs medium_fridge_v7 on every test set and on the
24 table photos (plain and with the table-mode crops used by the app).
Run: python _make06k.py, then execute the notebook from notebooks/.
"""
import json
import uuid
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# 06k. Модель покрупнее: YOLO11m на данных v7

Данные те же, что у `small_fridge_v7` (`data/processed/fridge_v7.yaml`, 06j), меняется только размер модели:
YOLO11s (9 млн параметров) → YOLO11m (20 млн). Обучение с весов COCO, как у v5 в 06h: 80 эпох, ранняя остановка
через 20, `hsv_v=0.5, scale=0.6`. Вопрос: даёт ли модель покрупнее прирост, который оправдывает вдвое более медленное
распознавание.
""")

code("""
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image
from ultralytics import YOLO

RUNS = Path("../runs").resolve()
REPORTS = Path("../reports")
PROC = Path("../data/processed").resolve()
TABLE = PROC.parent / "own_photos" / "table"
MIX_YAML = PROC / "fridge_v7.yaml"
SMALL, NAME = "small_fridge_v7", "medium_fridge_v7"
IMGSZ, BATCH, WORKERS, SEED = 640, 16, 4, 42
TRAIN_BATCH, EPOCHS, PATIENCE = 16, 80, 20
names = yaml.safe_load(MIX_YAML.read_text(encoding="utf-8"))["names"]
""")

md("## 1. Обучение")

code("""
best = RUNS / NAME / "weights" / "best.pt"
if best.exists():
    print(NAME, "— уже обучен, пропускаю")
else:
    YOLO("yolo11m.pt").train(data=str(MIX_YAML), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=TRAIN_BATCH,
                             workers=WORKERS, seed=SEED, deterministic=True, close_mosaic=10, hsv_v=0.5, scale=0.6,
                             project=str(RUNS), name=NAME, exist_ok=True, plots=True)
""")

md("## 2. Сравнение small vs medium на всех тестах (AP50 по 54 старым классам)")

code("""
EVAL = {}
for d in ["fridge_v5", "fridge_v6", "fridge_v7"]:
    for p in sorted((PROC / d).glob("eval_*.yaml")):
        EVAL.setdefault(p.stem.replace("eval_", ""), Path(yaml.safe_load(p.read_text(encoding="utf-8"))["val"]))
MODELS = [SMALL, NAME]
OLD54 = names[:54]
rows = []
for model_name in MODELS:
    model = YOLO(RUNS / model_name / "weights" / "best.pt")
    for tag, path in EVAL.items():
        y = PROC / "fridge_v7" / f"eval_{tag}.yaml"
        if not y.exists():
            with open(y, "w") as f:
                yaml.safe_dump({"train": str(path), "val": str(path), "names": names}, f, allow_unicode=True, sort_keys=False)
        m = model.val(data=str(y), split="val", imgsz=IMGSZ, batch=BATCH, plots=False, verbose=False,
                      project=str(RUNS), name=f"06k_{model_name}_{tag}", exist_ok=True)
        ap = pd.DataFrame({"AP50": m.box.ap50}, index=[names[int(c)] for c in m.box.ap_class_index])
        rows.append({"модель": model_name, "набор": tag, "AP50 54 класса": ap.loc[ap.index.isin(OLD54), "AP50"].mean(),
                     "мс на фото": m.speed["inference"]})
compare = pd.DataFrame(rows).round(3)
compare.to_csv(REPORTS / "medium_v7_summary.csv", index=False)
compare.pivot(index="набор", columns="модель", values="AP50 54 класса")[MODELS]
""")

md("""
## 3. Стол: список продуктов, обычный режим и режим приложения (целое фото + 4 куска по 60%)
""")

code("""
gt = {r.image: set(r.classes.split(";")) for r in pd.read_csv(TABLE / "presence.csv").itertuples()}

def run(model, im):
    r = model.predict(im, conf=0.05, imgsz=IMGSZ, verbose=False)[0]
    return [(names[c], s) for c, s in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())]

rows = []
for model_name in MODELS:
    model = YOLO(RUNS / model_name / "weights" / "best.pt")
    preds = {}
    for stem in gt:
        im = Image.open(TABLE / "images" / f"{stem}.jpg").convert("RGB")
        W, H = im.size
        tw, th = int(W * 0.6), int(H * 0.6)
        tiles = [b for x0 in (0, W - tw) for y0 in (0, H - th) for b in run(model, im.crop((x0, y0, x0 + tw, y0 + th)))]
        preds[stem] = (run(model, im), tiles)
    for t_full, t_tile in [(0.1, None), (0.2, None), (0.3, None), (0.2, 0.4), (0.15, 0.4), (0.2, 0.5)]:
        tp = fp = fn = 0
        for stem, g in gt.items():
            full, tiles = preds[stem]
            p = {c for c, s in full if s >= t_full} | ({c for c, s in tiles if s >= t_tile} if t_tile else set())
            tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append({"модель": model_name, "порог": t_full, "порог кусков": t_tile or "—", "precision": P, "recall": R,
                     "F1": 2 * P * R / max(P + R, 1e-9), "лишних на фото": fp / len(gt)})
table_q = pd.DataFrame(rows).round(3)
table_q.to_csv(REPORTS / "medium_v7_table.csv", index=False)
table_q
""")

md("""
## 4. Порог на холодильниках (уровень списка)
""")

code("""
def list_quality(model_name, img_dir, thresholds=(0.1, 0.15, 0.2, 0.25, 0.3, 0.4)):
    model = YOLO(RUNS / model_name / "weights" / "best.pt")
    imgs = sorted(Path(img_dir).glob("*"))
    preds = []
    for img in imgs:
        r = model.predict(str(img), conf=min(thresholds), imgsz=IMGSZ, verbose=False)[0]
        preds.append(list(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())))
    out = []
    for t in thresholds:
        tp = fp = fn = 0
        for img, boxes in zip(imgs, preds):
            lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
            g = {int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()} if lbl.exists() else set()
            p = {c for c, s in boxes if s >= t}
            tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
        P, Rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out.append({"порог": t, "F1": 2 * P * Rc / max(P + Rc, 1e-9)})
    return pd.DataFrame(out).round(3)

th = pd.concat([list_quality(m, EVAL[t]).assign(набор=t, модель=m) for m in MODELS
                for t in ["fif_test", "v2a_test", "oi_test", "fi_test", "sv_test"] if t in EVAL])
th.to_csv(REPORTS / "medium_v7_threshold.csv", index=False)
th.pivot_table(index="порог", columns=["набор", "модель"], values="F1")
""")

md("""
## Выводы

*Заполнить после запуска:* прирост medium над small на холодильниках / столе и цена по скорости; какую модель ставить
в приложение.
""")

for c in cells:
    c["id"] = uuid.uuid4().hex[:8]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("06k_medium_v7.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
