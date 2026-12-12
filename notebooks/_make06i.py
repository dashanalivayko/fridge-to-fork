"""Generates 06i_table_finetune_v6.ipynb: adds raw-ingredient datasets (table / cutting-board scenes) to the v5 mix
and fine-tunes small_fridge_v5 -> small_fridge_v6. Same rules as 06h: one copy per source photo, near-copies with every
existing train / valid / test set removed, missing classes completed by the previous model (conf >= 0.5).
Run: python _make06i.py, then execute the notebook from notebooks/.
"""
import json
import uuid
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)})

md("""
# 06i. Дообучение под стол: `small_fridge_v5` → `small_fridge_v6`

На 24 фото продуктов на столе (`data/own_photos/table`, разметка «что есть на фото», `presence.csv`) v5 находит
верно (precision ≈ 0.85), но только треть продуктов (recall ≈ 0.3): чаще всего пропускает яйца, лук, огурцы, мясо,
курицу, картофель, грибы, чеснок. В обучении почти нет сцен «сырые продукты на столе / доске».

Добавляем наборы Roboflow с такими сценами:

| папка | набор | что даёт |
|---|---|---|
| `nutrilens` | nutrilens-qvsz6/food-ingredients-detection-nxe34 v2 (без аугментации) | яйца, лук, огурцы, курица, говядина, свинина, морковь, капуста… |
| `ingredients_20` | my-workspace-idgwe/food-ingredients-2alny v5 | лук, чеснок, имбирь, перец, рыба, креветки, тофу… (если скачан) |

Правила как в 06h: из каждого набора — одна копия исходного фото, почти-копии (phash ≤ 10, с отражениями) с любыми
фото v5 (train / valid / test всех наборов) и со столом убираем; классы, которых в наборе нет, дорисовывает v5
(conf ≥ 0.5, IoU с готовой рамкой ≤ 0.5). Дальше дообучаем v5 на смеси «всё из v5 + новое» с меньшим lr.
""")

code("""
import os
import shutil
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import imagehash
from PIL import Image, ImageOps
from ultralytics import YOLO

RUNS = Path("../runs").resolve()
REPORTS = Path("../reports")
PROC = Path("../data/processed").resolve()
RAW = Path("../data/raw").resolve()
TABLE = RAW.parent / "own_photos" / "table"
V5_YAML = PROC / "fridge_v5.yaml"
OUT5, OUT6 = PROC / "fridge_v5", PROC / "fridge_v6"
MIX_YAML = PROC / "fridge_v6.yaml"
BASE, NAME = "small_fridge_v5", "small_fridge_v6"

IMGSZ, BATCH, WORKERS, SEED = 640, 16, 4, 42
TRAIN_BATCH, EPOCHS, PATIENCE = 32, 40, 10
PSEUDO_CONF, DUP_BITS = 0.5, 10
CAP_TRAIN, CAP_EVAL = 4000, 400          # per new dataset: keeps the old domains dominant and the run ~2-3 h

v5 = yaml.safe_load(V5_YAML.read_text(encoding="utf-8"))
names = v5["names"]
cls_id = {n: i for i, n in enumerate(names)}
assert len(names) == 55

def norm(s):
    return s.lower().replace(" ", "_").replace("-", "_")

def names_of(raw):
    n = yaml.safe_load((raw / "data.yaml").read_text(encoding="utf-8"))["names"]
    n = [n[i] for i in sorted(n)] if isinstance(n, dict) else n
    return [norm(x) for x in n]

NU_MAP = {"carrot": "carrot", "egg": "egg", "onion": "onion", "radish": "radish", "cabbage": "cabbage",
          "cucumber": "cucumber", "eggplant": "eggplant", "chicken": "chicken", "tomato": "tomato", "beef": "beef",
          "pork": "pork", "potato": "potato"}                                   # leek: no such class
IG_MAP = {"onion": "onion", "tomato": "tomato", "chicken": "chicken", "pork": "pork", "garlic": "garlic",
          "ginger": "ginger", "potato": "potato", "bell_pepper": "bell_pepper", "lemon": "lemon", "carrot": "carrot",
          "egg": "egg", "cucumber": "cucumber", "beef": "beef", "cauliflower": "cauliflower",
          "small_pepper": "chili_pepper", "shrimp": "prawn", "tofu": "bean_curd", "fish": "fish", "cabbage": "cabbage"}
NEW = {p: (RAW / folder, m) for p, folder, m in [("nu", "nutrilens", NU_MAP), ("ig", "ingredients_20", IG_MAP)]
       if (RAW / folder / "data.yaml").exists()}
for p, (raw, m) in NEW.items():
    assert set(m.values()) <= set(names)
    src_names = names_of(raw)
    print(f"{p}: {raw.name}, сопоставлено {len(set(src_names) & set(m))} из {len(src_names)} классов;",
          "без пары:", sorted(set(src_names) - set(m)), "| ключей нет в наборе:", sorted(set(m) - set(src_names)))
""")

code("""
BITS = (1 << np.arange(64, dtype=np.uint64)).astype(np.uint64)

def h64(im):
    return np.uint64((imagehash.phash(im).hash.flatten().astype(np.uint64) * BITS).sum())

def ph1(p):
    return h64(Image.open(p).convert("RGB"))

def hashes(paths):
    # m x 4: the photo and its three flips (Roboflow augmentations flip both ways)
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        out.append([h64(x) for x in (im, ImageOps.mirror(im), ImageOps.flip(im), ImageOps.flip(ImageOps.mirror(im)))])
    return np.array(out, dtype=np.uint64).reshape(-1, 4)

def near(R, H):
    # R: n reference hashes (unflipped), H: m x 4 candidates -> bool[m], Hamming distance <= DUP_BITS to any
    if len(R) == 0 or len(H) == 0:
        return np.zeros(len(H), dtype=bool)
    out = np.zeros(len(H), dtype=bool)
    for k in range(0, len(H), 256):
        d = np.bitwise_count(H[k:k + 256, :, None] ^ R[None, None, :])          # b x 4 x n
        out[k:k + 256] = d.min(axis=(1, 2)) <= DUP_BITS
    return out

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
    except OSError:
        shutil.copy(img, dst)
    (d / "labels" / f"{img.stem}.txt").write_text("".join(l + "\\n" for l in labels))

def read_labels(lbl, src_names, mapping):
    out = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            if line.strip():
                c, *box = line.split()
                n = src_names[int(c)]
                if n in mapping and len(box) == 4:
                    out.append(" ".join([str(cls_id[mapping[n]]), *box]))
    return out

OUT6.mkdir(parents=True, exist_ok=True)
""")

md("""
## 1. Хэши всех фото v5 (train / valid / test) и стола

Считаются один раз и кэшируются в `data/processed/fridge_v6/ref_hashes.npy`.
""")

code("""
ref_dirs = [Path(p) for p in v5["train"]] + [Path(p) for p in v5["val"]]
ref_dirs += [PROC / "detection_resplit" / "test" / "images"] + sorted(OUT5.glob("*_test/images")) + sorted(OUT5.glob("*_eval/images"))
ref_dirs += [TABLE / "images"]
ref_paths = sorted({p for d in ref_dirs if d.exists() for p in d.glob("*")})
cache = OUT6 / "ref_hashes.npy"
if cache.exists() and len(np.load(cache)) == len(ref_paths):
    R = np.load(cache)
else:
    R = np.array([ph1(p) for p in ref_paths], dtype=np.uint64)
    np.save(cache, R)
print("опорных фото:", len(R))
""")

md("""
## 2. Новые наборы: одна копия на фото, без почти-копий с v5 и между частями
""")

code("""
rng = random.Random(SEED)
built = {}
for prefix, (raw, mapping) in NEW.items():
    src_names = names_of(raw)
    parts = {part: sorted((raw / part / "images").glob("*")) for part in ["train", "valid", "test"] if (raw / part / "images").exists()}
    # keep photos that have at least one box of our classes
    for part, paths in parts.items():
        parts[part] = [p for p in paths if read_labels(p.parent.parent / "labels" / f"{p.stem}.txt", src_names, mapping)]
    H = {part: hashes(paths) for part, paths in parts.items()}
    kept = {}
    # train: drop near-copies of v5 / table, then of already kept train photos (internal duplicates)
    drop = near(R, H["train"])
    keep_idx, K = [], np.zeros(0, dtype=np.uint64)
    order = list(range(len(parts["train"])))
    rng.shuffle(order)
    for i in order:
        if drop[i]:
            continue
        if len(K) and near(K, H["train"][i:i + 1])[0]:
            continue
        keep_idx.append(i)
        K = np.append(K, H["train"][i, 0])
        if len(keep_idx) >= CAP_TRAIN:
            break
    kept["train"] = [parts["train"][i] for i in sorted(keep_idx)]
    R_new_train = K
    for part in ["valid", "test"]:
        if part not in parts:
            continue
        bad = near(R, H[part]) | near(R_new_train, H[part])
        idx = [i for i in range(len(parts[part])) if not bad[i]]
        rng.shuffle(idx)
        kept[part] = [parts[part][i] for i in sorted(idx[:CAP_EVAL])]
    for part, paths in kept.items():
        d = fresh(OUT6 / f"{prefix}_{part}")
        for p in paths:
            put(p, read_labels(p.parent.parent / "labels" / f"{p.stem}.txt", src_names, mapping), d)
    built[prefix] = {part: len(v) for part, v in kept.items()}
    print(prefix, {part: f"{len(parts[part])} -> {len(kept.get(part, []))}" for part in parts},
          f"(почти-копий с v5 в train: {int(drop.sum())})")
    # the next dataset must not repeat this one's photos either
    R = np.concatenate([R, H["train"][keep_idx, 0]] + [H[pt][[parts[pt].index(p) for p in kept[pt]], 0] for pt in ["valid", "test"] if pt in kept])

rows = []
for prefix in built:
    for part in ["train", "valid", "test"]:
        d = OUT6 / f"{prefix}_{part}" / "labels"
        if d.exists():
            rows += [{"set": f"{prefix}_{part}", "class": names[int(l.split()[0])]} for f in d.glob("*.txt") for l in f.read_text().splitlines() if l.strip()]
pd.DataFrame(rows).pivot_table(index="class", columns="set", aggfunc="size", fill_value=0)
""")

md("""
## 3. Недостающие классы дорисовывает v5

Как в 06h: только train и valid; классы, размеченные в самом наборе, не трогаем; рамку с IoU > 0.5 к готовой пропускаем.
""")

code("""
def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)

teacher = YOLO(RUNS / BASE / "weights" / "best.pt")
added = []
for prefix, (raw, mapping) in NEW.items():
    covered = {cls_id[v] for v in mapping.values()}
    for part in ["train", "valid"]:
        d = OUT6 / f"{prefix}_{part}"
        imgs = sorted((d / "images").glob("*"))
        for img in imgs:
            r = teacher.predict(str(img), conf=PSEUDO_CONF, imgsz=IMGSZ, verbose=False)[0]
            lbl = d / "labels" / f"{img.stem}.txt"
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
added.to_csv(REPORTS / "fridge_v6_pseudo.csv", index=False)
print(f"добавлено {len(added)} рамок псевдоразметки")
added.groupby("class").agg(рамок=("conf", "size"), средняя_уверенность=("conf", "mean")).round(2).sort_values("рамок", ascending=False).head(20)
""")

md("""
## 4. Конфиг и дообучение

Старт с весов v5, SGD с lr0 = 0.002 (в 5 раз меньше обычного), 40 эпох, ранняя остановка через 10;
аугментации как у v5 (`hsv_v=0.5, scale=0.6`).
""")

code("""
TRAIN = list(v5["train"]) + [str(OUT6 / f"{p}_train" / "images") for p in NEW]
VAL = list(v5["val"]) + [str(OUT6 / f"{p}_valid" / "images") for p in NEW if (OUT6 / f"{p}_valid").exists()]
with open(MIX_YAML, "w") as f:
    yaml.safe_dump({"train": TRAIN, "val": VAL, "names": names}, f, allow_unicode=True, sort_keys=False)
pd.DataFrame({"фото": {Path(p).parent.parent.name + "/" + Path(p).parent.name: len(list(Path(p).glob("*"))) for p in TRAIN}})
""")

code("""
best = RUNS / NAME / "weights" / "best.pt"
if best.exists():
    print(NAME, "— уже обучен, пропускаю")
else:
    YOLO(RUNS / BASE / "weights" / "best.pt").train(
        data=str(MIX_YAML), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=TRAIN_BATCH, workers=WORKERS,
        seed=SEED, deterministic=True, close_mosaic=10, optimizer="SGD", lr0=0.002, lrf=0.1, warmup_epochs=1,
        hsv_v=0.5, scale=0.6, project=str(RUNS), name=NAME, exist_ok=True, plots=True)
""")

md("""
## 5. Сравнение v5 → v6 на всех тестах
""")

code("""
EVAL = {t: Path(yaml.safe_load(p.read_text(encoding="utf-8"))["val"]) for t, p in
        ((p.stem.replace("eval_", ""), p) for p in sorted(OUT5.glob("eval_*.yaml")))}
for prefix in NEW:
    if (OUT6 / f"{prefix}_test").exists():
        EVAL[f"{prefix}_test"] = OUT6 / f"{prefix}_test" / "images"
OLD54 = names[:54]
MODELS = [BASE, NAME]
aps, rows = {}, []
for model_name in MODELS:
    model = YOLO(RUNS / model_name / "weights" / "best.pt")
    for tag, path in EVAL.items():
        y = OUT6 / f"eval_{tag}.yaml"
        with open(y, "w") as f:
            yaml.safe_dump({"train": str(path), "val": str(path), "names": names}, f, allow_unicode=True, sort_keys=False)
        m = model.val(data=str(y), split="val", imgsz=IMGSZ, batch=BATCH, plots=False, verbose=False,
                      project=str(RUNS), name=f"06i_{model_name}_{tag}", exist_ok=True)
        ap = pd.DataFrame({"AP50": m.box.ap50, "AP50-95": m.box.ap}, index=[names[int(c)] for c in m.box.ap_class_index])
        aps[(model_name, tag)] = ap
        rows.append({"модель": model_name, "набор": tag, "классов": len(ap), "AP50": ap["AP50"].mean(),
                     "AP50-95": ap["AP50-95"].mean(), "AP50 54 класса": ap.loc[ap.index.isin(OLD54), "AP50"].mean()})
compare = pd.DataFrame(rows).round(3)
compare.to_csv(REPORTS / "fridge_v6_summary.csv", index=False)
compare.pivot(index="набор", columns="модель", values="AP50 54 класса")[MODELS].loc[list(EVAL)]
""")

md("""
## 6. Стол: качество списка продуктов (разметка `presence.csv`, без рамок)

precision / recall / F1 по парам «фото — продукт»: продукт считается найденным, если на фото есть хотя бы одна
рамка этого класса с уверенностью ≥ порога.
""")

code("""
gt = {r.image: set(r.classes.split(";")) for r in pd.read_csv(TABLE / "presence.csv").itertuples()}
TH = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
rows = []
for model_name in MODELS:
    model = YOLO(RUNS / model_name / "weights" / "best.pt")
    preds = {}
    for stem in gt:
        r = model.predict(str(TABLE / "images" / f"{stem}.jpg"), conf=min(TH), imgsz=IMGSZ, verbose=False)[0]
        preds[stem] = [(names[c], s) for c, s in zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())]
    for t in TH:
        tp = fp = fn = 0
        for stem, g in gt.items():
            p = {c for c, s in preds[stem] if s >= t}
            tp, fp, fn = tp + len(g & p), fp + len(p - g), fn + len(g - p)
        P, Rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append({"модель": model_name, "порог": t, "precision": P, "recall": Rc, "F1": 2 * P * Rc / max(P + Rc, 1e-9),
                     "лишних на фото": fp / len(gt), "пропущено на фото": fn / len(gt)})
table_q = pd.DataFrame(rows).round(3)
table_q.to_csv(REPORTS / "threshold_v6_table.csv", index=False)
table_q.pivot(index="порог", columns="модель", values=["F1", "recall", "precision"])
""")

md("""
## 7. Порог на чужих холодильниках (как в 06h, уровень списка)
""")

code("""
def list_quality(model_name, img_dir, thresholds=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)):
    model = YOLO(RUNS / model_name / "weights" / "best.pt")
    imgs = sorted(Path(img_dir).glob("*"))
    preds = []
    for img in imgs:           # one image per call: a list passed to predict() is one batch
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
        out.append({"порог": t, "precision": P, "recall": Rc, "F1": 2 * P * Rc / max(P + Rc, 1e-9)})
    return pd.DataFrame(out).round(3)

th = pd.concat([list_quality(NAME, EVAL[t]).assign(набор=t) for t in ["fif_test", "v2a_test", "oi_test", "fi_test"] + [f"{p}_test" for p in NEW] if t in EVAL])
th.to_csv(REPORTS / "threshold_v6.csv", index=False)
th.pivot(index="порог", columns="набор", values="F1")
""")

md("""
## Выводы

*Заполнить после запуска:* сколько фото добавлено; v5 → v6 на старых тестах (не просели ли холодильники) и на новых;
стол — recall / F1 и порог для `CONF_TABLE`.
""")

for c in cells:
    c["id"] = uuid.uuid4().hex[:8]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("06i_table_finetune_v6.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out)
