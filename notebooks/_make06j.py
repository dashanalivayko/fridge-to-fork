"""Generates 06j_table_finetune_v7.ipynb from the 06i generator: four more Roboflow sets (home tables with several
raw ingredients + fridges), fine-tunes small_fridge_v6 -> small_fridge_v7 on "v6 mix + new", compares v5 / v6 / v7.
Same rules as 06h / 06i. Run: python _make06j.py, then execute the notebook from notebooks/.
"""
import re
from pathlib import Path

here = Path(__file__).parent
src = (here / "_make06i.py").read_text(encoding="utf-8")

INTRO = '''md("""
# 06j. Дообучение под стол, второй заход: `small_fridge_v6` → `small_fridge_v7`

v6 (06i) сильно вырос на своих новых тестах (nutrilens, ingredients_20), но на 24 фото стола recall остался ≈ 0.3:
в тех наборах 1–5 продуктов крупным планом. Здесь добавляем наборы, где продукты именно **лежат на домашнем столе
по несколько штук**, и ещё два набора холодильников:

| префикс | папка | набор | сцены |
|---|---|---|---|
| `sv` | `savor_ingredients` | savorgh-h5nhn/ingredients-detection-oe2q7 v1 | домашние столы, 3–8 продуктов: мясо, курица, овощи, яйца, рис |
| `iv` | `ingredient_v2` | kai-zryab/ingredient-detection-v2-byj1z v1 | столешницы, кухни, коллажи; овощи и яйца |
| `fn` | `fridge_indian` | ai-project-pji0a/ingredient-detection-5uzov v6 | холодильники: овощи, хлеб, молоко, масло, яйца |
| `ff` | `fridge_food_det` | objectdetectionlearning-4empo/fridgefooddetection-cxnl3 v1 | холодильники, 39 классов |

Правила как в 06h / 06i: одна копия на фото, почти-копии (phash ≤ 10, с отражениями) с любыми фото v6 (train / valid /
test всех наборов, включая nu / ig) и со столом убираем; недостающие классы дорисовывает v6 (conf ≥ 0.5). Старт с v6,
обучение на «всё из v6 + новое», сравнение v5 / v6 / v7.
""")
'''

# intro markdown
start = src.index('md("""\n# 06i')
end = src.index('""")', start) + len('""")\n')
src = src[:start] + INTRO + src[end:]
src = src.split('"""', 2)[2]          # drop the old module docstring (re-added below)

NEW_MAPS = '''SV_MAP = {"mango": "mango", "apple": "apple", "avocado": "avocado", "banana": "banana", "bell_pepper": "bell_pepper",
          "blueberry": "blueberry", "broccoli": "broccoli", "cabbage": "cabbage", "carrot": "carrot",
          "cauliflower": "cauliflower", "chicken": "chicken", "coriander": "cilantro", "cucumber": "cucumber",
          "egg": "egg", "eggplant": "eggplant", "fish": "fish", "garlic": "garlic", "ginger": "ginger", "lemon": "lemon",
          "small_pepper": "chili_pepper", "long_pepper": "chili_pepper", "mutton": "mutton", "okra": "okra",
          "onion": "onion", "orange": "orange", "pork": "pork", "potato": "potato", "pumpkin": "pumpkin",
          "radish": "radish", "rice": "rice", "shrimp": "prawn", "spring_onion": "green_onion",
          "strawberry": "strawberry", "tofu": "bean_curd", "tomato": "tomato", "zucchini": "zucchini"}
IV_MAP = {"avocado": "avocado", "bell_pepper": "bell_pepper", "cabbage": "cabbage", "carrot": "carrot",
          "cucumber": "cucumber", "egg": "egg", "eggplant": "eggplant", "garlic": "garlic", "onion": "onion",
          "potato": "potato", "pumpkin": "pumpkin", "tomato": "tomato", "zucchini": "zucchini"}
FN_MAP = {"apple": "apple", "bread": "bread", "brinjal": "eggplant", "butter": "butter", "cabbage": "cabbage",
          "capsicum": "bell_pepper", "carrots": "carrot", "cauliflower": "cauliflower", "chillies": "chili_pepper",
          "coriander": "cilantro", "cucumber": "cucumber", "egg": "egg", "garlic": "garlic", "ginger": "ginger",
          "lemon": "lemon", "lettuce": "lettuce", "milk": "milk", "okra": "okra", "onion": "onion", "potato": "potato",
          "pumpkin": "pumpkin", "tomato": "tomato"}
FF_MAP = {"apple": "apple", "banana": "banana", "beef": "beef", "ground_beef": "beef", "blueberry": "blueberry",
          "bread": "bread", "butter": "butter", "cabbage": "cabbage", "capsicum": "bell_pepper", "carrot": "carrot",
          "cheese": "cheese", "goat_cheese": "cheese", "chicken": "chicken", "cucumber": "cucumber", "egg": "egg",
          "eggplant": "eggplant", "ginger": "ginger", "green_chilly": "chili_pepper", "ham": "ham", "lemon": "lemon",
          "lime": "lime", "milk": "milk", "mushroom": "mushroom", "onion": "onion", "potato": "potato",
          "shrimp": "prawn", "strawberry": "strawberry", "tomato": "tomato", "fresh_cream": "cream",
          "heavy_cream": "cream"}
NEW = {p: (RAW / folder, m) for p, folder, m in [("sv", "savor_ingredients", SV_MAP), ("iv", "ingredient_v2", IV_MAP),
                                                 ("fn", "fridge_indian", FN_MAP), ("ff", "fridge_food_det", FF_MAP)]
       if (RAW / folder / "data.yaml").exists()}'''

a = src.index("NU_MAP = {")
b = src.index("for p, (raw, m) in NEW.items():")
src = src[:a] + NEW_MAPS + "\n" + src[b:]

src = src.replace('V5_YAML = PROC / "fridge_v5.yaml"', 'V5_YAML = PROC / "fridge_v6.yaml"   # base mix: v5 sets + nu / ig')
src = src.replace('OUT5, OUT6 = PROC / "fridge_v5", PROC / "fridge_v6"',
                  'OUT5, PREV, OUT6 = PROC / "fridge_v5", PROC / "fridge_v6", PROC / "fridge_v7"')
src = src.replace('MIX_YAML = PROC / "fridge_v6.yaml"', 'MIX_YAML = PROC / "fridge_v7.yaml"')
src = src.replace('BASE, NAME = "small_fridge_v5", "small_fridge_v6"', 'BASE, NAME = "small_fridge_v6", "small_fridge_v7"')
src = src.replace('ref_dirs += [TABLE / "images"]',
                  'ref_dirs += sorted(PREV.glob("*_test/images")) + [TABLE / "images"]')
src = src.replace('`data/processed/fridge_v6/ref_hashes.npy`', '`data/processed/fridge_v7/ref_hashes.npy`')
src = src.replace('MODELS = [BASE, NAME]', 'MODELS = ["small_fridge_v5", BASE, NAME]')
src = src.replace('''for prefix in NEW:
    if (OUT6 / f"{prefix}_test").exists():''', '''for prev in ["nu", "ig"]:
    EVAL[f"{prev}_test"] = PREV / f"{prev}_test" / "images"
for prefix in NEW:
    if (OUT6 / f"{prefix}_test").exists():''')
src = src.replace('[f"{p}_test" for p in NEW]', '[f"{p}_test" for p in ["nu", "ig", *NEW]]')
src = src.replace('Сравнение v5 → v6', 'Сравнение v5 / v6 / v7').replace('дорисовывает v5', 'дорисовывает v6')
src = src.replace('Старт с весов v5', 'Старт с весов v6').replace('аугментации как у v5', 'аугментации как у v5 / v6')
for old, new in [("fridge_v6_pseudo", "fridge_v7_pseudo"), ("fridge_v6_summary", "fridge_v7_summary"),
                 ("threshold_v6_table", "threshold_v7_table"), ('"threshold_v6.csv"', '"threshold_v7.csv"'),
                 ('name=f"06i_', 'name=f"06j_'), ("06i_table_finetune_v6.ipynb", "06j_table_finetune_v7.ipynb"),
                 ("v5 → v6 на старых тестах", "v5 / v6 / v7 на старых тестах")]:
    src = src.replace(old, new)

assert "NU_MAP" not in src and "fridge_v6_" not in src and '"small_fridge_v5", "small_fridge_v6"' not in src
src = '"""Generated by _make06j.py: builds 06j_table_finetune_v7.ipynb."""' + src
exec(compile(src, "_make06j_generated", "exec"), {"__file__": str(here / "_make06i.py")})
