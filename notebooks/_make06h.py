"""Generator for 06h_rebuild_v5.ipynb (kept next to the notebook so it survives scratch cleanup).

The machine with data/ and runs/ was lost. This notebook rebuilds every dataset from data/raw/ with the
rules of 03, 06c, 06e and 06f (same seeds -> same splits and tests), adds Open Images and Food Ingredients,
and trains in two passes: a teacher without pseudo-labels, then the final model on teacher-completed labels.
"""
import json, uuid
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# 06h · Пересборка с нуля и `small_fridge_v5`: + Open Images и Food Ingredients

Машина с `data/` и `runs/` недоступна, веса `small_fridge_v4` потеряны. Код, сплит SmartPantry
(`data/splits/resplit_v1.csv`) и отчёты остались в git. Здесь всё собирается заново из `data/raw/`
(`scripts/download_datasets.py`) **по тем же правилам и с теми же seed**, что в 03, 06c, 06e и 06f, —
тесты получаются те же, и цифры можно сравнивать с `reports/fridge_v4_*.csv`.

Новое:
1. **Open Images V7** (CC BY 4.0) — обычные фото (кухни, столы, рынки), 22 наших класса, как в 06g.
2. **Food Ingredients** (Roboflow `food-recipe-ingredient-images-0gnku/food-ingredients-dataset` v4, CC BY 4.0) —
   ~1 400 исходных фото продуктов на кухне и на рынке, 120 классов, около 45 совпадают с нашими.
3. **Псевдоразметка в два прохода.** Раньше недостающие классы дорисовывала прошлая модель (v2 → v3, v3 → v4).
   Её нет, поэтому сначала обучаем **учителя** на всех данных без дорисовки, он дорисовывает недостающие классы
   по тем же правилам (conf ≥ 0.5, не трогаем классы, размеченные в самом наборе, IoU > 0.5 с разметкой — пропуск),
   и на этих данных обучаем финальную модель.
4. Финальная модель: 80 эпох вместо 50 (данных почти вдвое больше) и чуть сильнее аугментации яркости и масштаба.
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
SPLIT_FILE = Path("../data/splits/resplit_v1.csv")
TABLE_DIR = RAW.parent / "own_photos" / "table"           # own table photos: images/ + labels/ (YOLO), test only
SP_RAW, AICOOK_RAW, FIF_RAW = RAW / "detection", RAW / "aicook", RAW / "food_in_fridge"
V2A_RAW, FOD_RAW = RAW / "fridge_contents_v2a", RAW / "fridge_object_detection"
FO_RAW, FP_RAW, FI_RAW = RAW / "fridge_objects", RAW / "fridge_products", RAW / "food_ingredients"
SP_OUT = PROC / "detection_resplit"
OUT = PROC / "fridge_v5"
TEACHER_YAML, MIX_YAML = PROC / "fridge_v5_teacher.yaml", PROC / "fridge_v5.yaml"

TEACHER, NAME = "small_v5_teacher", "small_fridge_v5"
IMGSZ, BATCH, WORKERS, SEED = 640, 16, 4, 42                 # same as 05 / 06*
TRAIN_BATCH = 32                                             # 16 GB GPU; only speed changes
TEACHER_EPOCHS, EPOCHS, PATIENCE = 50, 80, 20
PSEUDO_CONF, DUP_BITS = 0.5, 10
OI_PER_CLASS, OI_EVAL_PER_CLASS = 400, 60

def norm(s):
    return s.lower().replace(" ", "_").replace("-", "_")

def src(p):
    return p.name.split(".rf.")[0]

def names_of(raw, normalize=True):
    with open(raw / "data.yaml") as f:
        n = yaml.safe_load(f)["names"]
    n = [n[i] for i in sorted(n)] if isinstance(n, dict) else n
    return [norm(x) for x in n] if normalize else n

SP_NAMES = names_of(SP_RAW, normalize=False)
names = SP_NAMES + ["milk", "yoghurt", "apple", "strawberry", "bread", "ham", "cream"] + ["avocado", "blueberry"] + ["bacon"]
OLD54 = names[:54]
cls_id = {n: i for i, n in enumerate(names)}
assert len(names) == 55, len(names)
print(len(SP_NAMES), "SmartPantry +", len(names) - len(SP_NAMES), "=", len(names), "классов")
""")

code("""
# source class -> our class (from 06c / 06e / 06f, final versions)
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
           "bazlama": "bread", "blueberries": "blueberry"}
V2A_MAP = {"apple": "apple", "avocado": "avocado", "banana": "banana", "bell_pepper": "bell_pepper",
           "blueberries": "blueberry", "butter": "butter", "carrot": "carrot", "cheese": "cheese",
           "chicken": "chicken", "cucumber": "cucumber", "eggs": "egg", "lemon": "lemon", "lettuce": "lettuce",
           "lime": "lime", "milk": "milk", "orange": "orange", "strawberries": "strawberry", "tomato": "tomato",
           "yogurt": "yoghurt"}
FOD_MAP = {"apples": "apple", "banana": "banana", "banaa": "banana", "beans": "beans", "butter": "butter",
           "cabbage": "cabbage", "carrot": "carrot", "carrots": "carrot", "celery": "celery", "cheese": "cheese",
           "chicken_chest": "chicken", "eggs": "egg", "ginger": "ginger", "lemon": "lemon", "lettuce": "lettuce",
           "milk": "milk", "pork": "pork", "yogurt": "yoghurt", "bread": "bread", "bell_pepper": "bell_pepper",
           "paprika": "bell_pepper", "cucumber": "cucumber", "spring_onion": "green_onion",
           "tomato_puree": "tomato_paste"}
FO_MAP = {"avocado": "avocado", "bacon": "bacon", "butter": "butter", "cheese": "cheese", "eggs": "egg",
          "lemon": "lemon", "milk": "milk", "pepper": "bell_pepper", "tomatoes": "tomato", "yogurt": "yoghurt"}
FP_MAP = {"apple": "apple", "cheese": "cheese", "fete_cheese": "cheese", "egg": "egg", "milk": "milk",
          "orange": "orange", "potato": "potato", "tomato": "tomato", "yogurt": "yoghurt"}
# Food Ingredients (new): Nepali / South Asian names in brackets
FI_MAP = {"chili_pepper_(khursani)": "chili_pepper", "akabare_khursani": "chili_pepper", "mushroom": "mushroom",
          "egg": "egg", "potato": "potato", "radish": "radish", "capsicum": "bell_pepper", "cabbage": "cabbage",
          "onion": "onion", "tomato": "tomato", "beans": "beans", "long_beans_(bodi)": "beans",
          "okra_(bhindi)": "okra", "brinjal": "eggplant", "green_brinjal": "eggplant", "garlic": "garlic",
          "carrot": "carrot", "rice_(chamal)": "rice", "cucumber": "cucumber", "banana": "banana",
          "cheese": "cheese", "coriander_(dhaniya)": "cilantro", "lime_(kagati)": "lime", "avocado": "avocado",
          "bread": "bread", "pumpkin_(farsi)": "pumpkin", "pork": "pork", "chicken": "chicken",
          "onion_leaves": "green_onion", "lemon_(nimbu)": "lemon", "bacon": "bacon", "mutton": "mutton",
          "broccoli": "broccoli", "cauliflower": "cauliflower", "ham": "ham", "butter": "butter",
          "thukpa_noodles": "noodles", "chowmein_noodles": "noodles", "noodle": "noodles", "milk": "milk",
          "beef": "beef", "fish": "fish", "tofu": "bean_curd", "strawberry": "strawberry", "ginger": "ginger",
          "orange": "orange", "apple": "apple"}
OI_MAP = {"Apple": "apple", "Banana": "banana", "Orange": "orange", "Lemon": "lemon", "Tomato": "tomato",
          "Carrot": "carrot", "Broccoli": "broccoli", "Cabbage": "cabbage", "Cucumber": "cucumber",
          "Potato": "potato", "Bell pepper": "bell_pepper", "Zucchini": "zucchini", "Pumpkin": "pumpkin",
          "Mushroom": "mushroom", "Bread": "bread", "Cheese": "cheese", "Egg (Food)": "egg", "Milk": "milk",
          "Strawberry": "strawberry", "Mango": "mango", "Radish": "radish", "Shrimp": "prawn"}
for m in [AICOOK_MAP, FIF_MAP, V2A_MAP, FOD_MAP, FO_MAP, FP_MAP, FI_MAP, OI_MAP]:
    assert set(m.values()) <= set(names), set(m.values()) - set(names)

ai_names, fif_names, v2a_names = names_of(AICOOK_RAW), names_of(FIF_RAW), names_of(V2A_RAW)
fod_names, fo_names, fp_names, fi_names = names_of(FOD_RAW), names_of(FO_RAW), names_of(FP_RAW), names_of(FI_RAW)
for tag, n, m in [("aicook", ai_names, AICOOK_MAP), ("FiF", fif_names, FIF_MAP), ("v2a", v2a_names, V2A_MAP),
                  ("FOD", fod_names, FOD_MAP), ("Fridge objects", fo_names, FO_MAP), ("Fridge products", fp_names, FP_MAP),
                  ("Food Ingredients", fi_names, FI_MAP)]:
    print(f"{tag:17s} сопоставлено {len(set(n) & set(m)):3d} из {len(set(n)):3d} классов")
print("Food Ingredients, ключи FI_MAP, которых нет в наборе:", sorted(set(FI_MAP) - set(fi_names)))
""")

code("""
def ph(p, mirror=False):
    im = Image.open(p).convert("RGB")
    if mirror:
        im = ImageOps.mirror(im)
    return imagehash.phash(im).hash.flatten()

def hash_list(paths, mirror=False):
    return np.array([ph(p, mirror) for p in paths], dtype=np.uint8).reshape(-1, 64)

def min_dist(R, h):
    return (R != h).sum(axis=1).min() if len(R) else 64

def near_copy(R, paths):
    H, Hm = hash_list(paths), hash_list(paths, mirror=True)
    return np.array([min(min_dist(R, h), min_dist(R, hm)) <= DUP_BITS for h, hm in zip(H, Hm)], dtype=bool)

def fresh(d):
    if d.exists():
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    return d

def put(img, labels, d):
    dst = d / "images" / img.name
    try:
        os.link(img, dst)
    except OSError:                      # other drive (FiftyOne cache)
        shutil.copy(img, dst)
    (d / "labels" / f"{img.stem}.txt").write_text("".join(l + "\\n" for l in labels))

def read_labels(lbl, src_names, mapping):
    out = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            if line.strip():
                c, *box = line.split()
                n = src_names[int(c)]
                if n in mapping and len(box) == 4:           # boxes only; polygons are skipped
                    out.append(" ".join([str(cls_id[mapping[n]]), *box]))
    return out

def counts(prefix):
    rows = []
    for part in ["train", "valid", "test", "eval"]:
        d = OUT / f"{prefix}_{part}" / "labels"
        if d.exists():
            rows += [{"part": part, "class": names[int(l.split()[0])]} for f in d.glob("*.txt")
                     for l in f.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows).pivot_table(index="class", columns="part", aggfunc="size", fill_value=0)

OUT.mkdir(parents=True, exist_ok=True)
""")

md("""
## 1. SmartPantry: сплит из `resplit_v1.csv` (03)
""")

code("""
saved = pd.read_csv(SPLIT_FILE).set_index("image")["split"]
imgs = [p for s in ["train", "valid", "test"] for p in sorted((SP_RAW / s / "images").iterdir())
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
missing = {p.name for p in imgs} - set(saved.index)
assert not missing, f"{len(missing)} картинок нет в resplit_v1.csv — другая версия датасета?"
for s in ["train", "valid", "test"]:
    fresh(SP_OUT / s)
for p in imgs:
    s = saved[p.name]
    os.link(p, SP_OUT / s / "images" / p.name)
    lbl = p.parent.parent / "labels" / f"{p.stem}.txt"
    if lbl.exists():
        shutil.copy2(lbl, SP_OUT / s / "labels" / lbl.name)
with open(SP_OUT / "data.yaml", "w") as f:
    yaml.safe_dump({"path": str(SP_OUT), "train": "train/images", "val": "valid/images", "test": "test/images",
                    "nc": len(SP_NAMES), "names": SP_NAMES}, f, allow_unicode=True, sort_keys=False)
pd.Series({s: len(list((SP_OUT / s / "images").glob("*"))) for s in ["train", "valid", "test"]})
""")

md("""
## 2. aicook (06c): train и 154 проверочных фото
""")

code("""
for parts, d in [(["train"], fresh(OUT / "aicook_train")), (["valid", "test"], fresh(OUT / "aicook_eval"))]:
    for part in parts:
        for img in sorted((AICOOK_RAW / part / "images").glob("*")):
            put(img, read_labels(AICOOK_RAW / part / "labels" / f"{img.stem}.txt", ai_names, AICOOK_MAP), d)
print({d: len(list((OUT / d / "images").glob("*"))) for d in ["aicook_train", "aicook_eval"]})
""")

md("""
## 3. Food in Fridge (06c): без фото aicook, сплит группами
""")

code("""
def phash_bits(p):
    return imagehash.phash(Image.open(p).convert("RGB")).hash.flatten()

ai_imgs = sorted(AICOOK_RAW.glob("*/images/*"))
ai_sources = {src(p) for p in ai_imgs}
ai_unique = {}
for p in ai_imgs:
    ai_unique.setdefault(src(p), p)
H_ai = np.array([phash_bits(p) for p in ai_unique.values()], dtype=np.uint8)

fif = sorted(FIF_RAW.glob("*/images/*"))
H_fif = np.array([phash_bits(p) for p in fif], dtype=np.uint8)
d_ai = np.array([(H_ai != h).sum(axis=1).min() for h in H_fif])
from_aicook = np.array([src(p) in ai_sources for p in fif]) | (d_ai <= 10)
keep = [i for i in range(len(fif)) if not from_aicook[i]]
print(f"Food in Fridge: {len(fif)} фото, из них aicook: {from_aicook.sum()} — убираем (в 06c: 852 / 134)")

parent = {i: i for i in keep}
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i
def union(a, b):
    parent[find(a)] = find(b)
by_video = {}
for i in keep:
    stem = src(fif[i])
    if stem.startswith("vid"):
        by_video.setdefault(stem.split("_")[0], []).append(i)
for frames in by_video.values():
    for j in frames[1:]:
        union(frames[0], j)
for a_pos, a in enumerate(keep):
    close = np.where((H_fif[keep[a_pos + 1:]] != H_fif[a]).sum(axis=1) <= 10)[0]
    for c in close:
        union(a, keep[a_pos + 1 + c])
groups = {}
for i in keep:
    groups.setdefault(find(i), []).append(i)

rng = np.random.default_rng(42)
order = sorted(groups.values(), key=lambda g: (-len(g), rng.random()))
target = {"test": 0.2 * len(keep), "valid": 0.1 * len(keep)}
fif_split, filled = {}, {"test": 0, "valid": 0, "train": 0}
for g in order:
    part = next((s for s in ["test", "valid"] if filled[s] + len(g) <= target[s] * 1.15 and len(g) <= target[s] * 0.6), "train")
    for i in g:
        fif_split[i] = part
    filled[part] += len(g)
print(filled, "(в 06c: train / valid / test = 471 / 82 / 165)")
for part in ["train", "valid", "test"]:
    fresh(OUT / f"fif_{part}")
for i, part in fif_split.items():
    put(fif[i], read_labels(fif[i].parent.parent / "labels" / f"{fif[i].stem}.txt", fif_names, FIF_MAP), OUT / f"fif_{part}")
""")

md("""
## 4. Fridge contents v2a (06e)
""")

code("""
v2a = {}
for split in ["train", "valid", "test"]:
    for p in sorted((V2A_RAW / split / "images").glob("*")):
        d = v2a.setdefault(src(p), {"rf_split": split, "imgs": []})
        d["imgs"].append(p)
srcs = sorted(v2a)
first = [v2a[s]["imgs"][0] for s in srcs]
H, Hm = hash_list(first), hash_list(first, mirror=True)
print(len(srcs), "исходных фото (в 06e: 1 315)")

H_sp = hash_list(sorted(SP_RAW.glob("**/images/*")))
H_ref = {"aicook": hash_list(list(ai_unique.values())), "Food in Fridge": H_fif, "SmartPantry": H_sp}
dup = {k: np.array([min(min_dist(R, H[i]), min_dist(R, Hm[i])) <= DUP_BITS for i in range(len(srcs))]) for k, R in H_ref.items()}
drop = np.any(list(dup.values()), axis=0)
keep = [i for i in range(len(srcs)) if not drop[i]]
print("убираем", int(drop.sum()), "исходников (в 06e: 6)")

def series(s):
    if re.match(r"^\\d{8}_\\d{6}", s):
        return "серия одного автора"
    if re.match(r"^\\d{4}_jpe?g$", s):
        return "фото с номерами"
    return None

parent = {i: i for i in keep}
by_series = {}
for i in keep:
    if series(srcs[i]):
        by_series.setdefault(series(srcs[i]), []).append(i)
for members in by_series.values():
    for j in members[1:]:
        union(members[0], j)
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
    (forced if any(v2a[srcs[i]]["rf_split"] == "train" or series(srcs[i]) for i in g) else cands).append(g)
rng = np.random.default_rng(SEED)
rng.shuffle(cands)
n_cand = sum(map(len, cands))
v2a_split, n_test = {}, 0
for g in forced:
    for i in g:
        v2a_split[i] = "train"
for g in cands:
    part = "test" if n_test + len(g) <= 0.6 * n_cand else "valid"
    n_test += len(g) if part == "test" else 0
    for i in g:
        v2a_split[i] = part
for part in ["train", "valid", "test"]:
    fresh(OUT / f"v2a_{part}")
for i, part in v2a_split.items():
    img = first[i]
    put(img, read_labels(img.parent.parent / "labels" / f"{img.stem}.txt", v2a_names, V2A_MAP), OUT / f"v2a_{part}")
print(pd.Series(v2a_split).value_counts().to_dict(), "(в 06e: 1 097 / 85 / 127)")
""")

md("""
## 5. Fridge object detection (43 фото, тест) и Fridge objects (06f)
""")

code("""
d = fresh(OUT / "fod_eval")
fod_imgs = sorted(FOD_RAW.glob("*/images/*"))
for img in fod_imgs:
    put(img, read_labels(img.parent.parent / "labels" / f"{img.stem}.txt", fod_names, FOD_MAP), d)
print("fod_eval:", len(fod_imgs))

fo = {}
for split in ["train", "valid", "test"]:
    for p in sorted((FO_RAW / split / "images").glob("*")):
        fo.setdefault(src(p), {"rf_split": split, "imgs": []})["imgs"].append(p)
srcs = sorted(fo)
first = [fo[s]["imgs"][0] for s in srcs]
H, Hm = hash_list(first), hash_list(first, mirror=True)
print(len(srcs), "исходных фото Fridge objects (в 06f: 924)")

ref_paths = {"aicook": AICOOK_RAW, "Food in Fridge": FIF_RAW, "SmartPantry": SP_RAW, "v2a": V2A_RAW,
             "Fridge object detection": FOD_RAW, "Fridge products": FP_RAW}
dup = {}
for k, raw in ref_paths.items():
    R = hash_list(list({src(p): p for p in sorted(raw.glob("**/images/*"))}.values()))
    dup[k] = np.array([min(min_dist(R, H[i]), min_dist(R, Hm[i])) <= DUP_BITS for i in range(len(srcs))])
drop = np.any(list(dup.values()), axis=0)
keep = [i for i in range(len(srcs)) if not drop[i]]
print("убираем", int(drop.sum()), "исходников (в 06f: 29)")

parent = {i: i for i in keep}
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
fo_split, n_test = {}, 0
for g in forced:
    for i in g:
        fo_split[i] = "train"
for g in cands:
    part = "test" if n_test + len(g) <= 0.6 * n_cand else "valid"
    n_test += len(g) if part == "test" else 0
    for i in g:
        fo_split[i] = part
for part in ["train", "valid", "test"]:
    fresh(OUT / f"fo_{part}")
for i, part in fo_split.items():
    img = first[i]
    put(img, read_labels(img.parent.parent / "labels" / f"{img.stem}.txt", fo_names, FO_MAP), OUT / f"fo_{part}")
print(pd.Series(fo_split).value_counts().to_dict(), "(в 06f: 703 / 77 / 115)")

d = fresh(OUT / "fp_eval")
for p in {src(p): p for p in sorted(FP_RAW.glob("*/images/*"))}.values():
    put(p, read_labels(p.parent.parent / "labels" / f"{p.stem}.txt", fp_names, FP_MAP), d)
print("fp_eval:", len(list((d / "images").glob("*"))), "(в 06f: 66)")
""")

md("""
## 6. Open Images V7 (как в 06g)

По `OI_PER_CLASS` фото на класс из train, по `OI_EVAL_PER_CLASS` из validation и test. `only_matching=False` —
на фото, скачанном ради яблок, нужны и рамки бананов. Фото с рамками group-of или depiction у наших классов пропускаем.
""")

code("""
import fiftyone as fo_
import fiftyone.zoo as foz
import fiftyone.utils.openimages as fouo

oi_classes = set(fouo.get_classes(version="v7"))
print("нет в Open Images (пропускаем):", sorted(set(OI_MAP) - oi_classes))
OI_MAP = {k: v for k, v in OI_MAP.items() if k in oi_classes}

def det_field(ds):
    return next(iter(ds.get_field_schema(embedded_doc_type=fo_.Detections)))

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
                x, y, w, h = d.bounding_box
                boxes.append(f"{cls_id[OI_MAP[d.label]]} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
            kept += s.filepath not in recs
            recs[s.filepath] = boxes
        stats.append({"класс": c, "скачано": len(ds), "оставлено": kept})
    print(split, "—", len(recs), "фото")
    return recs, pd.DataFrame(stats)

oi = {}
oi["train"], st_train = collect("train", OI_PER_CLASS)
oi["valid"], _ = collect("validation", OI_EVAL_PER_CLASS)
oi["test"], st_test = collect("test", OI_EVAL_PER_CLASS)
st_train.merge(st_test, on="класс", suffixes=(" train", " test"))
""")

code("""
# near copies with all our sets, then OI valid / test vs OI train
ours = [p for d in sorted(OUT.glob("*/images")) if not d.parent.name.startswith(("oi_", "fi_"))
        for p in sorted(d.glob("*"))] + sorted(SP_OUT.glob("*/images/*"))
R_ours = hash_list(list({p.resolve(): p for p in ours}.values()))
print(len(R_ours), "наших фото для сравнения")
for part in ["train", "valid", "test"]:
    paths = [Path(p) for p in oi[part]]
    drop = near_copy(R_ours, paths)
    oi[part] = {str(p): oi[part][str(p)] for p, dr in zip(paths, drop) if not dr}
    print(f"OI {part}: убрано {int(drop.sum())}, осталось {len(oi[part])}")
R_oi_train = hash_list([Path(p) for p in oi["train"]])
for part in ["valid", "test"]:
    paths = [Path(p) for p in oi[part]]
    drop = near_copy(R_oi_train, paths)
    oi[part] = {str(p): oi[part][str(p)] for p, dr in zip(paths, drop) if not dr}
    print(f"OI {part} vs OI train: убрано {int(drop.sum())}")
for part in ["train", "valid", "test"]:
    d = fresh(OUT / f"oi_{part}")
    for p, labels in oi[part].items():
        put(Path(p), labels, d)
counts("oi")
""")

md("""
## 7. Food Ingredients (новый)

Имена файлов здесь не уникальны (399 разных фото называются `download_jpg`), поэтому группировать
по имени, как в других наборах, нельзя. valid / test Roboflow не аугментирует — каждое фото отдельное.
В train у каждого фото 3 копии со случайным отражением по горизонтали и вертикали, шумом и размытием:
среди фото с одинаковым именем объединяем почти-копии (phash ≤ 10 с учётом четырёх вариантов отражения)
и берём одну копию из группы. Почти-копии с остальными наборами убираем.
""")

code("""
def ph_flips(p):
    im = Image.open(p).convert("RGB")
    return [imagehash.phash(x).hash.flatten() for x in (im, ImageOps.mirror(im), ImageOps.flip(im), ImageOps.flip(ImageOps.mirror(im)))]

fi_parts = {part: sorted((FI_RAW / part / "images").glob("*")) for part in ["valid", "test"]}
by_name = {}
for p in sorted((FI_RAW / "train" / "images").glob("*")):
    by_name.setdefault(src(p), []).append(p)
fi_parts["train"] = []
for paths in by_name.values():
    V = np.array([ph_flips(p) for p in paths], dtype=np.uint8)          # n x 4 x 64
    par = list(range(len(paths)))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for a in range(len(paths)):
        close = ((V[a + 1:] != V[a, 0]).sum(axis=2) <= DUP_BITS).any(axis=1)
        for b in np.where(close)[0] + a + 1:
            par[f(int(b))] = f(a)
    fi_parts["train"] += [paths[i] for i in range(len(paths)) if f(i) == i]
print(f"FI train: {sum(map(len, by_name.values()))} файлов -> {len(fi_parts['train'])} исходных фото; "
      f"valid {len(fi_parts['valid'])}, test {len(fi_parts['test'])}")

R_all = np.concatenate([R_ours, R_oi_train, hash_list([Path(p) for p in list(oi["valid"]) + list(oi["test"])])])
for part in ["train", "valid", "test"]:
    paths = fi_parts[part]
    drop = near_copy(R_all, paths)
    fi_parts[part] = [p for p, dr in zip(paths, drop) if not dr]
    print(f"FI {part}: {len(paths)}, почти-копий с другими наборами {int(drop.sum())}")
R_fi_train = hash_list(fi_parts["train"])
for part in ["valid", "test"]:
    drop = near_copy(R_fi_train, fi_parts[part])
    fi_parts[part] = [p for p, dr in zip(fi_parts[part], drop) if not dr]
    print(f"FI {part} vs FI train: убрано {int(drop.sum())}")
for part, paths in fi_parts.items():
    d = fresh(OUT / f"fi_{part}")
    for p in paths:
        put(p, read_labels(p.parent.parent / "labels" / f"{p.stem}.txt", fi_names, FI_MAP), d)
counts("fi")
""")

md("""
## 8. Конфиги и проверка утечки
""")

code("""
def write_yaml(path, train, val):
    with open(path, "w") as f:
        yaml.safe_dump({"train": [str(p) for p in train], "val": val, "names": names}, f,
                       allow_unicode=True, sort_keys=False)

PREFIXES = ["aicook", "fif", "v2a", "fo", "oi", "fi"]
TRAIN = [SP_OUT / "train" / "images"] + [OUT / f"{p}_train" / "images" for p in PREFIXES]
VAL = [str(SP_OUT / "valid" / "images")] + [str(OUT / f"{p}_valid" / "images") for p in ["fif", "v2a", "fo", "oi", "fi"]]
write_yaml(TEACHER_YAML, TRAIN, VAL)
write_yaml(MIX_YAML, TRAIN, VAL)          # same folders; labels are completed by the teacher before final training

EVAL = {"our_test": SP_OUT / "test" / "images", "aicook": OUT / "aicook_eval" / "images",
        "fif_test": OUT / "fif_test" / "images", "v2a_test": OUT / "v2a_test" / "images",
        "fod": OUT / "fod_eval" / "images", "fo_test": OUT / "fo_test" / "images", "fp": OUT / "fp_eval" / "images",
        "oi_test": OUT / "oi_test" / "images", "fi_test": OUT / "fi_test" / "images"}
if (TABLE_DIR / "images").exists() and any((TABLE_DIR / "labels").glob("*.txt")):
    EVAL["own_table"] = TABLE_DIR / "images"
V4_TAG = {"our_test": "наш test", "aicook": "aicook", "fif_test": "FiF test", "v2a_test": "v2a test",
          "fod": "Fridge object detection (43)", "fo_test": "Fridge objects test", "fp": "Fridge products (66)"}
EVAL_YAML = {}
for tag, path in EVAL.items():
    EVAL_YAML[tag] = OUT / f"eval_{tag}.yaml"
    write_yaml(EVAL_YAML[tag], TRAIN, str(path))
display(pd.DataFrame({"фото": {f"{p.parent.parent.name}/{p.parent.name}": len(list(p.glob("*"))) for p in TRAIN}}))
display(pd.DataFrame({"фото": {t: len(list(p.glob("*"))) for t, p in EVAL.items()}}))
""")

code("""
H_train = np.concatenate([hash_list(sorted(p.glob("*"))) for p in TRAIN[1:]])   # SmartPantry is checked in 03
leak = []
for tag, path in EVAL.items():
    if tag in ("our_test", "aicook"):
        continue
    paths = sorted(path.glob("*"))
    dist = np.minimum([min_dist(H_train, h) for h in hash_list(paths)], [min_dist(H_train, h) for h in hash_list(paths, mirror=True)])
    leak.append({"набор": tag, "фото": len(dist), "почти-копий в train (≤ 6)": int((dist <= 6).sum()), "(≤ 10)": int((dist <= 10).sum())})
pd.DataFrame(leak)
""")

md("""
## 9. Проход 1: учитель (без псевдоразметки, настройки как у v4)
""")

code("""
def train(name, data, epochs, **aug):
    best = RUNS / name / "weights" / "best.pt"
    if best.exists():
        print(name, "— уже обучен, пропускаю")
    else:
        YOLO("yolo11s.pt").train(data=str(data), epochs=epochs, patience=PATIENCE, imgsz=IMGSZ, batch=TRAIN_BATCH,
                                 workers=WORKERS, seed=SEED, deterministic=True, close_mosaic=10,
                                 project=str(RUNS), name=name, exist_ok=True, plots=True, **aug)
    return best

teacher_pt = train(TEACHER, TEACHER_YAML, TEACHER_EPOCHS)
""")

md("""
## 10. Псевдоразметка недостающих классов учителем

Как в 06e / 06f: только train и valid; классы, которые размечены в самом наборе, не трогаем; рамку с IoU > 0.5
к существующей пропускаем. Наборы: v2a, Fridge objects, Open Images, Food Ingredients (SmartPantry, aicook и FiF,
как и раньше, не дорисовываем).
""")

code("""
def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)

COVERED = {"v2a": V2A_MAP, "fo": FO_MAP, "oi": OI_MAP, "fi": FI_MAP}
teacher = YOLO(teacher_pt)
added = []
for prefix, mapping in COVERED.items():
    covered = {cls_id[v] for v in mapping.values()}
    for part in ["train", "valid"]:
        d = OUT / f"{prefix}_{part}"
        marker = d / ".pseudo_done"
        if marker.exists():                  # labels were already completed in this build
            continue
        imgs = sorted((d / "images").glob("*"))
        for k in range(0, len(imgs), BATCH):
            for r in teacher.predict(imgs[k:k + BATCH], conf=PSEUDO_CONF, imgsz=IMGSZ, verbose=False):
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
        marker.write_text("done")
added = pd.DataFrame(added, columns=["set", "class", "conf"])
added.to_csv(REPORTS / "fridge_v5_pseudo.csv", index=False)
print(f"добавлено {len(added)} рамок псевдоразметки")
display(added.groupby("set").size().rename("рамок"))
added.groupby("class").agg(рамок=("conf", "size"), средняя_уверенность=("conf", "mean")).round(2).sort_values("рамок", ascending=False).head(25)
""")

md("""
## 11. Проход 2: финальная модель `small_fridge_v5`
""")

code("""
final_pt = train(NAME, MIX_YAML, EPOCHS, hsv_v=0.5, scale=0.6)
""")

md("""
## 12. Сравнение: v4 (из `reports/fridge_v4_summary.csv`) → учитель → v5

«AP50 54 класса» — среднее по классам v3/v4 без bacon, как в отчёте v4. Тесты пересобраны по тем же правилам и seed.
""")

code("""
MODELS = [TEACHER, NAME]
aps, rows = {}, []
for model_name in MODELS:
    for tag, y in EVAL_YAML.items():
        m = YOLO(RUNS / model_name / "weights" / "best.pt").val(
            data=str(y), split="val", imgsz=IMGSZ, batch=BATCH, plots=True, verbose=False,
            project=str(RUNS), name=f"06h_{model_name}_{tag}", exist_ok=True)
        ap = pd.DataFrame({"AP50": m.box.ap50, "AP50-95": m.box.ap}, index=[names[int(c)] for c in m.box.ap_class_index])
        aps[(model_name, tag)] = ap
        old = ap.loc[ap.index.isin(OLD54)]
        rows.append({"модель": model_name, "набор": tag, "классов": len(ap), "AP50": ap["AP50"].mean(),
                     "AP50-95": ap["AP50-95"].mean(), "AP50 54 класса": old["AP50"].mean(),
                     "мс/картинка": m.speed["inference"]})
compare = pd.DataFrame(rows).round(3)
compare.to_csv(REPORTS / "fridge_v5_summary.csv", index=False)

v4 = pd.read_csv(REPORTS / "fridge_v4_summary.csv")
v4 = v4[v4["модель"] == "small_fridge_v4"].set_index("набор")["AP50 54 класса"]
table = compare.pivot(index="набор", columns="модель", values="AP50 54 класса")[MODELS]
table.insert(0, "small_fridge_v4 (отчёт)", [v4.get(V4_TAG.get(t), np.nan) for t in table.index])
table.loc[list(EVAL)]
""")

code("""
per = []
for tag in EVAL:
    t = pd.DataFrame({m: aps[(m, tag)]["AP50"] for m in MODELS})
    t["прирост"] = t[NAME] - t[TEACHER]
    t.insert(0, "набор", tag)
    per.append(t)
per = pd.concat(per).round(3)
per.to_csv(REPORTS / "fridge_v5_per_class.csv")
per.loc[per["набор"].isin(["oi_test", "fi_test", "own_table"])].sort_values(NAME)
""")

md("""
## 13. Порог (уровень списка продуктов, как в 08)
""")

code("""
def list_quality(model_name, img_dir, thresholds=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)):
    model = YOLO(RUNS / model_name / "weights" / "best.pt")
    imgs = sorted(Path(img_dir).glob("*"))
    # one image per call: a list passed to predict() becomes a single batch and runs out of GPU memory
    preds = []
    for img in imgs:
        r = model.predict(str(img), conf=min(thresholds), imgsz=IMGSZ, verbose=False)[0]
        preds.append(list(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())))
    out = []
    for t in thresholds:
        tp = fp = fn = 0
        for img, boxes in zip(imgs, preds):
            lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
            gt = {int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()} if lbl.exists() else set()
            pr = {c for c, p in boxes if p >= t}
            tp, fp, fn = tp + len(gt & pr), fp + len(pr - gt), fn + len(gt - pr)
        p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out.append({"порог": t, "precision": p, "recall": rc, "F1": 2 * p * rc / max(p + rc, 1e-9),
                    "лишних на фото": fp / len(imgs), "пропущено на фото": fn / len(imgs)})
    return pd.DataFrame(out).round(3)

th = []
for tag in ["fif_test", "v2a_test", "oi_test", "fi_test", "own_table"]:
    if tag in EVAL:
        th.append(list_quality(NAME, EVAL[tag]).assign(набор=tag))
th = pd.concat(th)
th.to_csv(REPORTS / "threshold_v5.csv", index=False)
th.pivot(index="порог", columns="набор", values="F1")
""")

md("""
## Выводы

*Заполнить после запуска:* сколько фото в каждом наборе после фильтров и совпали ли сплиты с 06c / 06e / 06f;
сколько рамок дорисовал учитель; AP50 v4 → учитель → v5 на чужих холодильниках, Open Images, Food Ingredients
и своих фото со стола; пороги для холодильника и стола.
""")

for c in cells:
    c["id"] = uuid.uuid4().hex[:8]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("notebooks/06h_rebuild_v5.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
