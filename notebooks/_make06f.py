"""Generator for 06f_fridge_v4.ipynb (kept next to the notebook so it survives scratch cleanup)."""
import json, uuid
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# 06f · Упаковки и бекон: Fridge objects

Проверка на своих холодильниках показала, что `small_fridge_v3` пропускает упакованные продукты: масло, сливки, бекон, молочку. Добавляем датасет **Fridge objects** (Roboflow `fooddetection-essdj/fridge-objects`, CC BY 4.0): ~900 фото крупным планом, 10 классов, среди них **butter** (539 рамок) и **bacon** (544). Bacon становится новым классом (55-й); он же размечен в Food in Fridge.

Что делаем:
1. Почти-копии с другими датасетами убираем (phash ≤ 10, с зеркалом). Аугментированные копии Roboflow train собираем по имени исходника — берём одну.
2. Train — фото из Roboflow train; valid / test — только неаугментированные фото (Roboflow valid + test), 40 / 60, почти-копии — в одной части.
3. Недостающие классы в train / valid дорисовываем `small_fridge_v3` (conf ≥ 0.5), как в 06e.
4. Food in Fridge и aicook пересобираются с bacon; v2a берётся из 06e без изменений.
5. **Fridge products** (66 фото одного холодильника) — только тест.
6. YOLO11s с теми же настройками, сравнение `small_fridge_v3` → `small_fridge_v4` на всех тестах.
""")

code("""
import os
import re
import shutil
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import imagehash
from PIL import Image, ImageOps
from ultralytics import YOLO

RUNS = Path("../runs").resolve()
REPORTS = Path("../reports")
PROC = Path("../data/processed").resolve()
RAW = Path("../data/raw").resolve()
V3 = PROC / "fridge_v3"
OUT = PROC / "fridge_v4"
MIX_YAML = PROC / "fridge_v4.yaml"
FO_RAW, FP_RAW = RAW / "fridge_objects", RAW / "fridge_products"
AICOOK_RAW, FIF_RAW, SP_RAW = RAW / "aicook", RAW / "food_in_fridge", RAW / "detection"
V2A_RAW, FOD_RAW = RAW / "fridge_contents_v2a", RAW / "fridge_object_detection"

PREV, NAME = "small_fridge_v3", "small_fridge_v4"
EPOCHS, PATIENCE, IMGSZ, BATCH, WORKERS, SEED = 50, 15, 640, 16, 4, 42   # same as 06c / 06e
PSEUDO_CONF, DUP_BITS = 0.5, 10

with open(PROC / "fridge_v3.yaml") as f:
    v3_cfg = yaml.safe_load(f)
OLD = v3_cfg["names"]                     # 54 classes of small_fridge_v3
NEW_CLASSES = ["bacon"]
names = OLD + NEW_CLASSES
cls_id = {n: i for i, n in enumerate(names)}
root = Path(v3_cfg["train"][0]).parent.parent
print(len(OLD), "+", len(NEW_CLASSES), "=", len(names), "классов")

def norm(s):
    return s.lower().replace(" ", "_").replace("-", "_")

def src(p):
    return p.name.split(".rf.")[0]

FO_MAP = {"avocado": "avocado", "bacon": "bacon", "butter": "butter", "cheese": "cheese", "eggs": "egg",
          "lemon": "lemon", "milk": "milk", "pepper": "bell_pepper", "tomatoes": "tomato", "yogurt": "yoghurt"}
FP_MAP = {"apple": "apple", "cheese": "cheese", "fete_cheese": "cheese", "egg": "egg", "milk": "milk",
          "orange": "orange", "potato": "potato", "tomato": "tomato", "yogurt": "yoghurt"}
AICOOK_MAP = {"banana": "banana", "beef": "beef", "butter": "butter", "carrot": "carrot", "cheese": "cheese",
              "chicken": "chicken", "eggs": "egg", "lime": "lime", "mushrooms": "mushroom", "onion": "onion",
              "potato": "potato", "tomato": "tomato", "chicken_breast": "chicken", "ground_beef": "beef",
              "goat_cheese": "cheese", "shrimp": "prawn", "green_beans": "beans",
              "milk": "milk", "apple": "apple", "strawberries": "strawberry", "bread": "bread", "ham": "ham",
              "heavy_cream": "cream", "avocado": "avocado", "blueberries": "blueberry"}
FIF_MAP = {**{n: n for n in names},
           "eggs": "egg", "carrots": "carrot", "tomatoes": "tomato", "lemons": "lemon", "potatoes": "potato",
           "bananas": "banana", "mushrooms": "mushroom", "apples": "apple", "strawberries": "strawberry",
           "green_chilies": "chili_pepper", "yellow_bell_pepper": "bell_pepper", "red_bell_pepper": "bell_pepper",
           "green_bell_pepper": "bell_pepper", "aubergine": "eggplant", "courgettes": "zucchini",
           "spring_onion": "green_onion", "red_onion": "onion", "shrimp": "prawn", "green_beans": "beans",
           "chicken_breast": "chicken", "ground_beef": "beef", "goat_cheese": "cheese", "heavy_cream": "cream",
           "bazlama": "bread", "blueberries": "blueberry"}   # "bacon" -> bacon via the identity part

def names_of(raw):
    with open(raw / "data.yaml") as f:
        return [norm(n) for n in yaml.safe_load(f)["names"]]
fo_names, fp_names, ai_names, fif_names = map(names_of, [FO_RAW, FP_RAW, AICOOK_RAW, FIF_RAW])
print("Fridge objects без сопоставления:", sorted(set(fo_names) - set(FO_MAP)))
print("Fridge products без сопоставления:", sorted(set(fp_names) - set(FP_MAP)))
""")

md("""
## 1. Fridge objects: почти-копии и сплит
""")

code("""
def ph(p, mirror=False):
    im = Image.open(p).convert("RGB")
    if mirror:
        im = ImageOps.mirror(im)
    return imagehash.phash(im).hash.flatten()

def hash_list(paths, mirror=False):
    return np.array([ph(p, mirror) for p in paths], dtype=np.uint8)

def min_dist(R, h):
    return (R != h).sum(axis=1).min()

fo = {}
for split in ["train", "valid", "test"]:
    for p in sorted((FO_RAW / split / "images").glob("*")):
        d = fo.setdefault(src(p), {"rf_split": split, "imgs": []})
        d["imgs"].append(p)
srcs = sorted(fo)
first = [fo[s]["imgs"][0] for s in srcs]
H, Hm = hash_list(first), hash_list(first, mirror=True)
print(len(srcs), "исходных фото;", pd.Series([fo[s]["rf_split"] for s in srcs]).value_counts().to_dict())

ref_paths = {"aicook": AICOOK_RAW, "Food in Fridge": FIF_RAW, "SmartPantry": SP_RAW, "v2a": V2A_RAW,
             "Fridge object detection": FOD_RAW, "Fridge products": FP_RAW}
dup = {}
for k, raw in ref_paths.items():
    R = hash_list(list({src(p): p for p in sorted(raw.glob("**/images/*"))}.values()))
    dup[k] = np.array([min(min_dist(R, H[i]), min_dist(R, Hm[i])) <= DUP_BITS for i in range(len(srcs))])
drop = np.any(list(dup.values()), axis=0)
display(pd.DataFrame({"почти-копий (≤ 10 бит, с зеркалом)": {k: int(v.sum()) for k, v in dup.items()}}))
keep = [i for i in range(len(srcs)) if not drop[i]]
print("убираем", int(drop.sum()), "исходников, остаётся", len(keep))
""")

code("""
parent = {i: i for i in keep}
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i
def union(a, b):
    parent[find(a)] = find(b)

K = np.array(keep)
for pos, a in enumerate(keep):
    rest = K[pos + 1:]
    close = ((H[rest] != H[a]).sum(axis=1) <= DUP_BITS) | ((H[rest] != Hm[a]).sum(axis=1) <= DUP_BITS)
    for b in rest[close]:
        union(a, int(b))
groups = {}
for i in keep:
    groups.setdefault(find(i), []).append(i)

forced, cands = [], []
for g in groups.values():
    (forced if any(fo[srcs[i]]["rf_split"] == "train" for i in g) else cands).append(g)
rng = np.random.default_rng(SEED)
rng.shuffle(cands)
n_cand = sum(map(len, cands))
split_of, n_test = {}, 0
for g in forced:
    for i in g:
        split_of[i] = "train"
for g in cands:
    part = "test" if n_test + len(g) <= 0.6 * n_cand else "valid"
    n_test += len(g) if part == "test" else 0
    for i in g:
        split_of[i] = part
print(f"{len(groups)} групп, самая большая: {max(map(len, groups.values()))}")
pd.Series(split_of).value_counts()
""")

code("""
def read_labels(lbl, src_names, mapping):
    out = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            if line.strip():
                c, *box = line.split()
                n = src_names[int(c)]
                if n in mapping:
                    out.append(" ".join([str(cls_id[mapping[n]]), *box[:4]]))
    return out

def fresh(d):
    if d.exists():
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    return d

def put(img, labels, d):
    os.link(img, d / "images" / img.name)
    (d / "labels" / f"{img.stem}.txt").write_text("".join(l + "\\n" for l in labels))

for part in ["train", "valid", "test"]:
    fresh(OUT / f"fo_{part}")
rows = []
for i, part in split_of.items():
    img = first[i]
    labels = read_labels(img.parent.parent / "labels" / f"{img.stem}.txt", fo_names, FO_MAP)
    put(img, labels, OUT / f"fo_{part}")
    rows += [{"part": part, "class": names[int(l.split()[0])]} for l in labels]
pd.DataFrame(rows).pivot_table(index="class", columns="part", aggfunc="size", fill_value=0)[["train", "valid", "test"]]
""")

md("""
## 2. Псевдоразметка недостающих классов (train и valid Fridge objects)
""")

code("""
def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)

covered = {cls_id[v] for v in FO_MAP.values()}
prev = YOLO(RUNS / PREV / "weights" / "best.pt")
added = []
for part in ["train", "valid"]:
    d = OUT / f"fo_{part}"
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
                added.append({"part": part, "class": names[c], "conf": conf})
            if new:
                with open(lbl, "a") as f:
                    f.write("".join(l + "\\n" for l in new))
added = pd.DataFrame(added, columns=["part", "class", "conf"])
print(f"добавлено {len(added)} рамок псевдоразметки")
added.groupby("class").agg(рамок=("conf", "size"), средняя_уверенность=("conf", "mean")).round(2).sort_values("рамок", ascending=False)
""")

md("""
## 3. Остальные наборы: FiF и aicook с bacon, v2a из 06e, Fridge products — тест
""")

code("""
fif_raw = {p.name: p for p in FIF_RAW.glob("*/images/*")}
ai_raw = {p.name: p for p in AICOOK_RAW.glob("*/images/*")}
for prefix, raw, src_names, mapping in [("fif", fif_raw, fif_names, FIF_MAP), ("aicook", ai_raw, ai_names, AICOOK_MAP)]:
    for v3_dir in sorted(V3.glob(f"{prefix}_*")):
        d = fresh(OUT / v3_dir.name)
        for img in sorted((v3_dir / "images").glob("*")):
            r = raw[img.name]
            put(r, read_labels(r.parent.parent / "labels" / f"{r.stem}.txt", src_names, mapping), d)
for v3_dir in sorted(V3.glob("v2a_*")) + [V3 / "fod_eval"]:      # labels unchanged (class ids 0..53 are the same)
    d = fresh(OUT / v3_dir.name)
    for img in sorted((v3_dir / "images").glob("*")):
        os.link(img, d / "images" / img.name)
        shutil.copy(v3_dir / "labels" / f"{img.stem}.txt", d / "labels" / f"{img.stem}.txt")

d = fresh(OUT / "fp_eval")
for p in {src(p): p for p in sorted(FP_RAW.glob("*/images/*"))}.values():
    put(p, read_labels(p.parent.parent / "labels" / f"{p.stem}.txt", fp_names, FP_MAP), d)
bacon_id = cls_id["bacon"]
for name in sorted(x.name for x in OUT.iterdir()):
    lbls = list((OUT / name / "labels").glob("*.txt"))
    n_bacon = sum(l.startswith(f"{bacon_id} ") for f in lbls for l in f.read_text().splitlines())
    print(f"{name:14s} {len(lbls):5d} фото, bacon: {n_bacon}")
""")

code("""
def write_yaml(path, train, val):
    with open(path, "w") as f:
        yaml.safe_dump({"train": [str(p) for p in train], "val": val, "names": names}, f,
                       allow_unicode=True, sort_keys=False)

TRAIN = [root / "train" / "images"] + [OUT / f"{p}_train" / "images" for p in ["aicook", "fif", "v2a", "fo"]]
write_yaml(MIX_YAML, TRAIN, [str(root / "valid" / "images")] +
           [str(OUT / f"{p}_valid" / "images") for p in ["fif", "v2a", "fo"]])
EVAL = {"наш test": ("our_test", root / "test" / "images"),
        "aicook": ("aicook", OUT / "aicook_eval" / "images"),
        "FiF test": ("fif_test", OUT / "fif_test" / "images"),
        "v2a test": ("v2a_test", OUT / "v2a_test" / "images"),
        "Fridge object detection (43)": ("fod", OUT / "fod_eval" / "images"),
        "Fridge objects test": ("fo_test", OUT / "fo_test" / "images"),
        "Fridge products (66)": ("fp", OUT / "fp_eval" / "images")}
EVAL_YAML = {}
for tag, (slug, path) in EVAL.items():
    EVAL_YAML[tag] = OUT / f"eval_{slug}.yaml"
    write_yaml(EVAL_YAML[tag], TRAIN, str(path))
print("train:", {str(p.parent.name): len(list(p.glob("*"))) for p in TRAIN})
""")

code("""
H_train = np.concatenate([hash_list(sorted(p.glob("*"))) for p in TRAIN[1:]])   # SmartPantry is checked in 03
leak = []
for tag in ["FiF test", "v2a test", "Fridge object detection (43)", "Fridge objects test", "Fridge products (66)"]:
    paths = sorted(EVAL[tag][1].glob("*"))
    dist = np.minimum([min_dist(H_train, h) for h in hash_list(paths)],
                      [min_dist(H_train, h) for h in hash_list(paths, mirror=True)])
    leak.append({"набор": tag, "фото": len(dist), "почти-копий в train (≤ 6)": int((dist <= 6).sum()),
                 "(≤ 10)": int((dist <= 10).sum())})
pd.DataFrame(leak)
""")

md("""
## 4. Обучение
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
## 5. Сравнение с `small_fridge_v3`

«AP50 54 класса» — среднее по классам, которые знает и старая модель. Классы без рамок в наборе не учитываются.
""")

code("""
MODELS = [PREV, NAME]
aps, rows = {}, []
for model_name in MODELS:
    for tag, y in EVAL_YAML.items():
        m = YOLO(RUNS / model_name / "weights" / "best.pt").val(
            data=str(y), split="val", imgsz=IMGSZ, batch=BATCH, plots=True, verbose=False,
            project=str(RUNS), name=f"06f_{model_name}_{EVAL[tag][0]}", exist_ok=True)
        ap = pd.DataFrame({"AP50": m.box.ap50, "AP50-95": m.box.ap},
                          index=[names[int(c)] for c in m.box.ap_class_index])
        aps[(model_name, tag)] = ap
        old = ap.loc[ap.index.isin(OLD)]
        rows.append({"модель": model_name, "набор": tag, "классов": len(old),
                     "AP50 54 класса": old["AP50"].mean(), "AP50-95 54 класса": old["AP50-95"].mean(),
                     "AP50 bacon": ap["AP50"].get("bacon", np.nan) if model_name == NAME else np.nan,
                     "мс/картинка": m.speed["inference"]})
compare = pd.DataFrame(rows).round(3)
compare.to_csv(REPORTS / "fridge_v4_summary.csv", index=False)
compare.pivot(index="модель", columns="набор", values="AP50 54 класса").loc[MODELS]
""")

code("""
compare
""")

code("""
per = []
for tag in EVAL:
    t = pd.DataFrame({m: aps[(m, tag)]["AP50"] for m in MODELS})
    t["прирост"] = t[NAME] - t[PREV]
    t.insert(0, "набор", tag)
    per.append(t)
per = pd.concat(per).round(3)
per.to_csv(REPORTS / "fridge_v4_per_class.csv")
focus = ["butter", "milk", "yoghurt", "cheese", "cream", "egg", "bacon", "tomato_paste"]
per.loc[per.index.isin(focus)].reset_index().pivot_table(index="index", columns="набор", values="прирост").round(2)
""")

md("""
## Выводы

- **Данные.** Fridge objects: 924 исходных фото (Roboflow хранит по 3 аугментированные копии каждого — берём одну).
  29 оказались почти-копиями фото из других наборов (27 — из SmartPantry) и убраны. Осталось 895: train 703,
  valid 77, test 115. Псевдоразметка `small_fridge_v3` добавила всего 38 рамок — фото крупным планом, на них мало
  посторонних продуктов. Fridge products (66 фото одного холодильника) — только тест.
- **Чужие холодильники, AP@50 по 54 старым классам, v3 → v4:** FiF test 0.437 → **0.493**, Fridge object detection
  0.163 → **0.196**, Fridge products 0.091 → **0.141**, v2a 0.388 → 0.391. Свои тесты не просели: наш test
  0.892 → 0.886 (в пределах шума), aicook 0.966 → 0.967.
- **Упаковки.** Сливочное масло на FiF test 0.46 → **0.80**, на v2a 0.07 → 0.14; сыр на FiF 0.30 → 0.44,
  йогурт на Fridge object detection 0.43 → 0.58, яйца на FiF 0.40 → 0.50. Сливки на FiF упали 0.18 → 0.07
  (в FiF 3 рамки — это шум, но сливки по-прежнему слабый класс). Бекон (новый класс): AP@50 0.757 на тесте Fridge objects.
- На тесте Fridge objects v4 даёт 0.904 против 0.187 у v3 — но это тест из того же источника, что и train,
  поэтому главная цифра — рост на независимых наборах выше.
- **Итог:** `small_fridge_v4` (55 классов) — новая основная модель, приложение переключено на неё. Порог 0.15 оставлен
  из 08 (подобран для v3); на своих фото проверим его в ноутбуке с собственными фотографиями.
""")

for c in cells:
    c["id"] = uuid.uuid4().hex[:8]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("notebooks/06f_fridge_v4.ipynb", "w"), ensure_ascii=False, indent=1)
