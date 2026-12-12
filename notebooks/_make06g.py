"""Generator for 06g_open_images.ipynb (kept next to the notebook so it survives scratch cleanup)."""
import json, uuid
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# 06g · Продукты вне холодильника: Open Images V7

`small_fridge_v4` хорошо работает на холодильниках из своих наборов, но плохо — на чужих и на фото «продукты на столе»:
все наборы для обучения — холодильники или студийные снимки. Добавляем **Open Images V7** (CC BY 4.0):
обычные фото — кухни, столы, рынки, — только классы, которые совпадают с нашими.

Что делаем:
1. Скачиваем через FiftyOne по `OI_PER_CLASS` фото на класс из train Open Images, по `OI_EVAL_PER_CLASS` — из validation и test.
2. Убираем фото с рамками «group of» (одна рамка на кучу яблок) и «depiction» (рисунки, игрушки) — у нас таких нет.
3. Почти-копии с нашими наборами убираем (phash ≤ 10, с зеркалом).
4. Недостающие классы в train / valid дорисовываем `small_fridge_v4` (conf ≥ 0.5), как в 06e / 06f.
5. *(Необязательно)* Roboflow **Food Ingredients** (`food-recipe-ingredient-images-0gnku/food-ingredients-dataset`) —
   если экспорт YOLO лежит в `data/raw/food_ingredients/`.
6. *(Необязательно)* свои фото со стола в `data/own_photos/table/` (`images/` + `labels/`, YOLO) — только тест.
7. YOLO11s с теми же настройками, сравнение `small_fridge_v4` → `small_fridge_v5` на всех тестах.

Нужен `pip install fiftyone`. Картинки FiftyOne кладёт в `~/fiftyone/open-images-v7/`.
""")

code("""
import os
import shutil
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import imagehash
from PIL import Image, ImageOps
from ultralytics import YOLO
import fiftyone as fo
import fiftyone.zoo as foz
import fiftyone.utils.openimages as fouo

RUNS = Path("../runs").resolve()
REPORTS = Path("../reports")
PROC = Path("../data/processed").resolve()
RAW = Path("../data/raw").resolve()
V4 = PROC / "fridge_v4"
OUT = PROC / "fridge_v5"
MIX_YAML = PROC / "fridge_v5.yaml"
FI_RAW = RAW / "food_ingredients"                       # Roboflow export, YOLO format (optional)
TABLE_DIR = RAW.parent / "own_photos" / "table"         # own table photos, test only (optional)

PREV, NAME = "small_fridge_v4", "small_fridge_v5"
EPOCHS, PATIENCE, IMGSZ, BATCH, WORKERS, SEED = 50, 15, 640, 16, 4, 42   # same as 06c / 06e / 06f
PSEUDO_CONF, DUP_BITS = 0.5, 10
OI_PER_CLASS, OI_EVAL_PER_CLASS = 400, 60

with open(PROC / "fridge_v4.yaml") as f:
    v4_cfg = yaml.safe_load(f)
names = v4_cfg["names"]                   # 55 classes of small_fridge_v4, unchanged
cls_id = {n: i for i, n in enumerate(names)}
print(len(names), "классов")

def norm(s):
    return s.lower().replace(" ", "_").replace("-", "_")

def src(p):
    return p.name.split(".rf.")[0]

# Open Images class -> ours. Spelling is checked against the official list below.
OI_MAP = {"Apple": "apple", "Banana": "banana", "Orange": "orange", "Lemon": "lemon", "Tomato": "tomato",
          "Carrot": "carrot", "Broccoli": "broccoli", "Cabbage": "cabbage", "Cucumber": "cucumber",
          "Potato": "potato", "Bell pepper": "bell_pepper", "Zucchini": "zucchini", "Pumpkin": "pumpkin",
          "Mushroom": "mushroom", "Bread": "bread", "Cheese": "cheese", "Egg (Food)": "egg", "Milk": "milk",
          "Strawberry": "strawberry", "Mango": "mango", "Radish": "radish", "Shrimp": "prawn"}
oi_classes = set(fouo.get_classes(version="v7"))
print("нет в Open Images (пропускаем):", sorted(set(OI_MAP) - oi_classes))
OI_MAP = {k: v for k, v in OI_MAP.items() if k in oi_classes}
assert set(OI_MAP.values()) <= set(names)
print(len(OI_MAP), "классов Open Images ->", len(set(OI_MAP.values())), "наших")
""")

md("""
## 1. Open Images: скачивание и фильтр

Каждый класс качаем отдельно — так набор сбалансирован. `only_matching=False`: на фото, скачанном ради яблок,
нужны и рамки бананов. Фото, где у наших классов есть рамка group-of или depiction, пропускаем целиком.
""")

code("""
def det_field(ds):
    return next(iter(ds.get_field_schema(embedded_doc_type=fo.Detections)))

def flag(d, k):
    return d.has_field(k) and bool(d[k])

def collect(split, per_class):
    recs, stats = {}, []
    for c in OI_MAP:
        ds = foz.load_zoo_dataset("open-images-v7", split=split, label_types=["detections"], classes=[c],
                                  max_samples=per_class, shuffle=True, seed=SEED, only_matching=False,
                                  dataset_name=f"oi7-{split}-{norm(c)}-{per_class}")
        field, kept = det_field(ds), 0
        for s in ds.select_fields(field):
            dets = [d for d in (s[field].detections if s[field] else []) if d.label in OI_MAP]
            if not dets or any(flag(d, "IsGroupOf") or flag(d, "IsDepiction") for d in dets):
                continue
            boxes = []
            for d in dets:
                x, y, w, h = d.bounding_box                       # relative, top-left corner
                boxes.append(f"{cls_id[OI_MAP[d.label]]} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
            if s.filepath not in recs:
                kept += 1
            recs[s.filepath] = boxes
        stats.append({"класс": c, "скачано": len(ds), "оставлено": kept})
    print(split, "—", len(recs), "фото")
    return recs, pd.DataFrame(stats)

oi = {}
oi["train"], st_train = collect("train", OI_PER_CLASS)
oi["valid"], st_valid = collect("validation", OI_EVAL_PER_CLASS)
oi["test"], st_test = collect("test", OI_EVAL_PER_CLASS)
st_train.merge(st_test, on="класс", suffixes=(" train", " test"))
""")

md("""
## 2. Почти-копии с нашими наборами
""")

code("""
def ph(p, mirror=False):
    im = Image.open(p).convert("RGB")
    if mirror:
        im = ImageOps.mirror(im)
    return imagehash.phash(im).hash.flatten()

def hash_list(paths, mirror=False):
    return np.array([ph(p, mirror) for p in paths], dtype=np.uint8)

def near_copy(R, paths):
    if len(R) == 0 or len(paths) == 0:
        return np.zeros(len(paths), dtype=bool)
    H, Hm = hash_list(paths), hash_list(paths, mirror=True)
    return np.array([min((R != h).sum(axis=1).min(), (R != hm).sum(axis=1).min()) <= DUP_BITS for h, hm in zip(H, Hm)])

ours = sorted(V4.glob("*/images/*")) + sorted(Path(v4_cfg["train"][0]).parent.parent.glob("*/images/*"))  # + SmartPantry
R_ours = hash_list(list({p.resolve(): p for p in ours}.values()))
print(len(R_ours), "наших фото для сравнения")

for part in ["train", "valid", "test"]:
    paths = [Path(p) for p in oi[part]]
    drop = near_copy(R_ours, paths)
    oi[part] = {str(p): oi[part][str(p)] for p, d in zip(paths, drop) if not d}
    print(f"{part}: убрано {int(drop.sum())}, осталось {len(oi[part])}")

# OI valid / test against OI train (the same photo is sometimes uploaded twice)
R_train = hash_list([Path(p) for p in oi["train"]])
for part in ["valid", "test"]:
    paths = [Path(p) for p in oi[part]]
    drop = near_copy(R_train, paths)
    oi[part] = {str(p): oi[part][str(p)] for p, d in zip(paths, drop) if not d}
    print(f"{part} vs OI train: убрано {int(drop.sum())}")
""")

code("""
def fresh(d):
    if d.exists():
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    return d

def put(img, labels, d, name=None):
    dst = d / "images" / (name or img.name)
    try:
        os.link(img, dst)
    except OSError:                       # ~/fiftyone may be on another drive
        shutil.copy(img, dst)
    (d / "labels" / f"{dst.stem}.txt").write_text("".join(l + "\\n" for l in labels))

rows = []
for part in ["train", "valid", "test"]:
    d = fresh(OUT / f"oi_{part}")
    for p, labels in oi[part].items():
        put(Path(p), labels, d)
        rows += [{"part": part, "class": names[int(l.split()[0])]} for l in labels]
pd.DataFrame(rows).pivot_table(index="class", columns="part", aggfunc="size", fill_value=0)[["train", "valid", "test"]]
""")

md("""
## 3. *(Необязательно)* Roboflow Food Ingredients

Скачать с Roboflow в формате **YOLOv11** и распаковать в `data/raw/food_ingredients/` (там должен быть `data.yaml`).
Ячейка покажет классы, которых нет в `FI_MAP`, — их надо дописать или осознанно пропустить.
""")

code("""
FI_MAP = {**{n: n for n in names},
          "eggs": "egg", "carrots": "carrot", "tomatoes": "tomato", "lemons": "lemon", "potatoes": "potato",
          "bananas": "banana", "mushrooms": "mushroom", "apples": "apple", "strawberries": "strawberry",
          "onions": "onion", "oranges": "orange", "cucumbers": "cucumber", "limes": "lime",
          "shrimp": "prawn", "green_beans": "beans", "chicken_breast": "chicken", "ground_beef": "beef",
          "bell_peppers": "bell_pepper", "pepper": "bell_pepper", "spring_onion": "green_onion",
          "aubergine": "eggplant", "courgette": "zucchini", "yogurt": "yoghurt", "blueberries": "blueberry",
          "avocados": "avocado", "heavy_cream": "cream", "tofu": "bean_curd"}
USE_FI = (FI_RAW / "data.yaml").exists()
fi_sets = []
if USE_FI:
    with open(FI_RAW / "data.yaml") as f:
        fi_names = [norm(n) for n in yaml.safe_load(f)["names"]]
    print("классы:", fi_names)
    print("без сопоставления:", sorted(set(fi_names) - set(FI_MAP)))

    def read_labels(lbl):
        out = []
        for line in (lbl.read_text().splitlines() if lbl.exists() else []):
            if line.strip():
                c, *box = line.split()
                if len(box) == 4 and fi_names[int(c)] in FI_MAP:       # boxes only, polygons are skipped
                    out.append(" ".join([str(cls_id[FI_MAP[fi_names[int(c)]]]), *box]))
        return out

    R_all = np.concatenate([R_ours, R_train])
    for part in ["train", "valid", "test"]:
        first = list({src(p): p for p in sorted((FI_RAW / part / "images").glob("*"))}.values())   # one per augmented group
        drop = near_copy(R_all, first)
        d = fresh(OUT / f"fi_{part}")
        for p, dr in zip(first, drop):
            if not dr:
                put(p, read_labels(p.parent.parent / "labels" / f"{p.stem}.txt"), d)
        fi_sets.append(part)
        print(f"{part}: {len(first)} исходных фото, почти-копий {int(drop.sum())}")
else:
    print("data/raw/food_ingredients не найден — пропускаю")
""")

md("""
## 4. Псевдоразметка недостающих классов (train и valid)

На фото Open Images часто есть наши продукты без рамок (лук, чеснок, зелень — их в Open Images нет).
Без рамок модель выучит их как фон, поэтому дорисовываем `small_fridge_v4`, как в 06e / 06f.
""")

code("""
def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)

prev = YOLO(RUNS / PREV / "weights" / "best.pt")
targets = [("oi", {cls_id[v] for v in OI_MAP.values()})]
if USE_FI:
    targets.append(("fi", {cls_id[FI_MAP[n]] for n in fi_names if n in FI_MAP}))
added = []
for prefix, covered in targets:
    for part in ["train", "valid"]:
        d = OUT / f"{prefix}_{part}"
        imgs = sorted((d / "images").glob("*"))
        for k in range(0, len(imgs), BATCH):
            for r in prev.predict(imgs[k:k + BATCH], conf=PSEUDO_CONF, imgsz=IMGSZ, verbose=False):
                lbl = d / "labels" / f"{Path(r.path).stem}.txt"
                gt = [list(map(float, l.split()[1:])) for l in lbl.read_text().splitlines() if l.strip()]
                new = []
                for c, box, conf in zip(r.boxes.cls.int().tolist(), r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                    if c in covered or any(iou(box, g) > 0.5 for g in gt):
                        continue
                    new.append(f"{c} " + " ".join(f"{v:.6f}" for v in box))
                    added.append({"set": f"{prefix}_{part}", "class": names[c], "conf": conf})
                if new:
                    with open(lbl, "a") as f:
                        f.write("".join(l + "\\n" for l in new))
added = pd.DataFrame(added, columns=["set", "class", "conf"])
print(f"добавлено {len(added)} рамок псевдоразметки")
added.groupby("class").agg(рамок=("conf", "size"), средняя_уверенность=("conf", "mean")).round(2).sort_values("рамок", ascending=False)
""")

md("""
## 5. Конфиги: train / valid / тесты
""")

code("""
def write_yaml(path, train, val):
    with open(path, "w") as f:
        yaml.safe_dump({"train": [str(p) for p in train], "val": val, "names": names}, f,
                       allow_unicode=True, sort_keys=False)

new_prefixes = ["oi"] + (["fi"] if USE_FI else [])
TRAIN = [Path(p) for p in v4_cfg["train"]] + [OUT / f"{p}_train" / "images" for p in new_prefixes]
VAL = list(v4_cfg["val"]) + [str(OUT / f"{p}_valid" / "images") for p in new_prefixes]
write_yaml(MIX_YAML, TRAIN, VAL)

EVAL = {}
for y in sorted(V4.glob("eval_*.yaml")):                      # all 06f tests, unchanged
    with open(y) as f:
        EVAL[y.stem.removeprefix("eval_")] = Path(yaml.safe_load(f)["val"])
EVAL["open_images_test"] = OUT / "oi_test" / "images"
if USE_FI:
    EVAL["food_ingredients_test"] = OUT / "fi_test" / "images"
if (TABLE_DIR / "images").exists():
    EVAL["own_table"] = TABLE_DIR / "images"
EVAL_YAML = {}
for tag, path in EVAL.items():
    EVAL_YAML[tag] = OUT / f"eval_{tag}.yaml"
    write_yaml(EVAL_YAML[tag], TRAIN, str(path))
print("train:", {f"{p.parent.parent.name}/{p.parent.name}": len(list(p.glob("*"))) for p in TRAIN})
print("тесты:", {t: len(list(p.glob("*"))) for t, p in EVAL.items()})
""")

md("""
## 6. Обучение
""")

code("""
best = RUNS / NAME / "weights" / "best.pt"
if best.exists():
    print(NAME, "— уже обучен, пропускаю")
else:
    YOLO("yolo11s.pt").train(data=str(MIX_YAML), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=BATCH,
                             workers=WORKERS, seed=SEED, deterministic=True, close_mosaic=10,
                             project=str(RUNS), name=NAME, exist_ok=True, plots=True)
""")

md("""
## 7. Сравнение с `small_fridge_v4`
""")

code("""
MODELS = [PREV, NAME]
aps, rows = {}, []
for model_name in MODELS:
    for tag, y in EVAL_YAML.items():
        m = YOLO(RUNS / model_name / "weights" / "best.pt").val(
            data=str(y), split="val", imgsz=IMGSZ, batch=BATCH, plots=True, verbose=False,
            project=str(RUNS), name=f"06g_{model_name}_{tag}", exist_ok=True)
        ap = pd.DataFrame({"AP50": m.box.ap50, "AP50-95": m.box.ap},
                          index=[names[int(c)] for c in m.box.ap_class_index])
        aps[(model_name, tag)] = ap
        rows.append({"модель": model_name, "набор": tag, "классов": len(ap),
                     "AP50": ap["AP50"].mean(), "AP50-95": ap["AP50-95"].mean(),
                     "мс/картинка": m.speed["inference"]})
compare = pd.DataFrame(rows).round(3)
compare.to_csv(REPORTS / "fridge_v5_summary.csv", index=False)
compare.pivot(index="модель", columns="набор", values="AP50").loc[MODELS]
""")

code("""
per = []
for tag in EVAL:
    t = pd.DataFrame({m: aps[(m, tag)]["AP50"] for m in MODELS})
    t["прирост"] = t[NAME] - t[PREV]
    t.insert(0, "набор", tag)
    per.append(t)
per = pd.concat(per).round(3)
per.to_csv(REPORTS / "fridge_v5_per_class.csv")
per.sort_values("прирост")
""")

md("""
## 8. Порог для режима «стол» (если есть свои фото)

Как в 08: на уровне списка продуктов — какие классы нашлись на фото против размеченных.
`CONF_TABLE` в `backend/app/config.py` пока не подобран (0.30).
""")

code("""
def list_quality(model_name, img_dir, thresholds=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)):
    model = YOLO(RUNS / model_name / "weights" / "best.pt")
    imgs = sorted(Path(img_dir).glob("*"))
    preds = list(model.predict(imgs, conf=min(thresholds), imgsz=IMGSZ, verbose=False, stream=True))
    out = []
    for t in thresholds:
        tp = fp = fn = 0
        for img, r in zip(imgs, preds):
            lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
            gt = {int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()} if lbl.exists() else set()
            pr = {c for c, p in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist()) if p >= t}
            tp, fp, fn = tp + len(gt & pr), fp + len(pr - gt), fn + len(gt - pr)
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out.append({"модель": model_name, "порог": t, "precision": p, "recall": rc, "F1": 2 * p * rc / max(p + rc, 1e-9),
                    "лишних на фото": fp / len(imgs), "пропущено на фото": fn / len(imgs)})
    return out

if "own_table" in EVAL:
    th = pd.DataFrame(sum([list_quality(m, EVAL["own_table"]) for m in MODELS], [])).round(3)
    th.to_csv(REPORTS / "threshold_table.csv", index=False)
    display(th)
else:
    print("своих фото со стола нет (data/own_photos/table/images) — порог не подбираем")
""")

md("""
## Выводы

*Заполнить после запуска:* сколько фото Open Images осталось после фильтров, AP50 v4 → v5 на чужих холодильниках,
на Open Images test и на своих фото со стола; не просели ли свои тесты; выбранный порог для стола.
""")

for c in cells:
    c["id"] = uuid.uuid4().hex[:8]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("notebooks/06g_open_images.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
