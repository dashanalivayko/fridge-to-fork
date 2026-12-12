"""Recipe search over the Food.com index built in notebooks/07_recipes_prep.ipynb.

The user has a list of products (detector classes plus anything typed by hand) and a set of
staples / pantry items. For every recipe we count what is missing, keep recipes that need at most
`max_missing` purchases and fit the calorie / protein limits, and rank them:
fewer purchases first, then more of the user's products used, then a smoothed rating.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

# --- calorie norm --------------------------------------------------------------------------------

ACTIVITY = {"minimal": 1.2, "light": 1.375, "moderate": 1.55, "high": 1.725, "extreme": 1.9}
GOAL = {"lose": 0.85, "keep": 1.0, "gain": 1.10}
MEAL_SHARE = {"breakfast": 0.25, "lunch": 0.35, "dinner": 0.30, "snack": 0.10}
LIGHT_KCAL = 150     # the daily norm is (almost) used up: only light dishes
# Food.com tags that do not fit the meal
MEAL_EXCLUDE_TAGS = {"breakfast": ["beverages", "cocktails", "condiments-etc", "sauces"],
                     "lunch": ["desserts", "beverages", "cocktails", "condiments-etc", "sauces", "breads"],
                     "dinner": ["desserts", "beverages", "cocktails", "condiments-etc", "sauces", "breads"],
                     "snack": ["cocktails", "condiments-etc", "sauces"]}
# Food.com tags that fit the meal best: such recipes go up in the ranking
MEAL_PREFER_TAGS = {"breakfast": ["breakfast"], "lunch": ["main-dish", "soups-stews", "salads", "lunch"],
                    "dinner": ["main-dish", "soups-stews", "salads"], "snack": ["snacks", "appetizers"]}


def daily_calories(sex: str, age: float, weight_kg: float, height_cm: float,
                   activity: str = "light", goal: str = "keep") -> float:
    """Mifflin-St Jeor resting energy x activity factor x goal factor, kcal per day."""
    bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + (5 if sex == "male" else -161)
    return bmr * ACTIVITY[activity] * GOAL[goal]


def meal_calories(daily_kcal: float, meal: str, tolerance: float = 0.15) -> tuple[float, float]:
    """Calorie window for one portion of the given meal: share of the daily norm +- tolerance."""
    target = daily_kcal * MEAL_SHARE[meal]
    return target * (1 - tolerance), target * (1 + tolerance)


def meal_window(daily_kcal: float, meal: str, eaten_kcal: float = 0.0, eaten_meals=(),
                tolerance: float = 0.15) -> tuple[float | None, float]:
    """Calorie window for the next dish of `meal` given today's diary: what is left of the daily norm is split
    between this meal and the meals not eaten yet, in MEAL_SHARE proportions. With an empty diary it equals
    meal_calories()."""
    left = daily_kcal - eaten_kcal
    open_meals = {m for m in MEAL_SHARE if m not in eaten_meals} | {meal}
    target = left * MEAL_SHARE[meal] / sum(MEAL_SHARE[m] for m in open_meals)
    if target < LIGHT_KCAL:
        return None, LIGHT_KCAL
    return target * (1 - tolerance), target * (1 + tolerance)


# --- word normalisation: must match notebooks/07_recipes_prep.ipynb ------------------------------

IRREGULAR = {"leaves": "leaf", "halves": "half", "loaves": "loaf"}


def words(s: str) -> tuple[str, ...]:
    out = []
    for w in re.findall(r"[a-z]+", s.lower()):
        if w in IRREGULAR:
            w = IRREGULAR[w]
        elif w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith("oes"):
            w = w[:-2]
        elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
            w = w[:-1]
        out.append(w)
    return tuple(out)


def contains(ws: tuple[str, ...], p: tuple[str, ...]) -> bool:
    return any(ws[i:i + len(p)] == p for i in range(len(ws) - len(p) + 1))


# --- index ---------------------------------------------------------------------------------------

@dataclass
class SearchResult:
    recipes: pd.DataFrame        # top_k rows, best first
    n_candidates: int            # recipes that passed all filters
    n_cook_now: int              # of them, nothing to buy (substitutions allowed)


def unit_of(item: str, classes) -> str:
    """Key of an ingredient in the substitution graph: 'class:<detector class>' or 'v:<Food.com string>'."""
    return f"class:{item}" if item in classes else f"v:{item}"


class RecipeIndex:
    """Sparse "recipe x ingredient" matrices; one search is two sparse mat-vec products."""

    PRIOR_RATING, PRIOR_WEIGHT = 4.6, 5     # Bayesian smoothing of the 1-5 star rating

    def __init__(self, recipes: pd.DataFrame, staples: list[str], pantry: list[str], classes: list[str]):
        self.df = recipes.reset_index(drop=True)
        self.df["name"] = self.df["name"].str.split().str.join(" ")
        self.classes = list(classes)
        self.staples, self.pantry = list(staples), list(pantry)
        cls_id = self.cls_id = {c: i for i, c in enumerate(self.classes)}
        n = len(self.df)

        # detector classes: multi-hot (recipes x classes)
        rows = [r for r, lst in enumerate(self.df["classes"]) for _ in lst]
        cols = [cls_id[c] for lst in self.df["classes"] for c in lst]
        self.C = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(self.classes)))

        # everything else (staples, pantry, other) over one vocabulary of ingredient strings
        aux = [list(a) + list(b) + list(c) for a, b, c in zip(self.df["staples"], self.df["pantry"], self.df["other"])]
        self.vocab = sorted({i for lst in aux for i in lst})
        self.vid = {v: i for i, v in enumerate(self.vocab)}
        rows = [r for r, lst in enumerate(aux) for _ in lst]
        cols = [self.vid[i] for lst in aux for i in lst]
        self.A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(self.vocab)))
        self.vocab_words = [words(v) for v in self.vocab]
        # every ingredient string (for exclusions such as "no mushrooms")
        self.all_ingr = sorted({i for lst in self.df["ingredients"] for i in lst})
        aid = {v: i for i, v in enumerate(self.all_ingr)}
        rows = [r for r, lst in enumerate(self.df["ingredients"]) for _ in lst]
        cols = [aid[i] for lst in self.df["ingredients"] for i in lst]
        self.F = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(self.all_ingr)))
        self.all_words = [words(v) for v in self.all_ingr]
        # staple / pantry keyword -> vocabulary entries that contain it
        self.keyword_hits = {k: np.array([contains(w, words(k)) for w in self.vocab_words])
                             for k in self.staples + self.pantry}

        r = self.df["rating"].fillna(self.PRIOR_RATING).to_numpy()
        m = self.df["n_ratings"].to_numpy()
        self.bayes = (self.PRIOR_WEIGHT * self.PRIOR_RATING + r * m) / (self.PRIOR_WEIGHT + m)
        self._tag_cache: dict[str, np.ndarray] = {}
        self.subs: dict[str, list] = {}

    # --- substitutions (notebooks/10_substitutions.ipynb) ------------------------------------------

    def _known(self, unit: str) -> bool:
        return unit[6:] in self.cls_id if unit.startswith("class:") else unit[2:] in self.vid

    def set_substitutes(self, subs: dict[str, list]) -> None:
        """subs: unit -> [[substitute unit, P(substitute | unit), count], ...], best first."""
        self.subs = {}
        for u, lst in subs.items():
            ok = [s for s in lst if self._known(s[0])]
            if self._known(u) and ok:
                self.subs[u] = ok
        self._build_title_masks()

    def _build_title_masks(self):
        """Which ingredients of each recipe are named in its title (head word, e.g. "pork" in "pork chops")."""
        cr, cc, vr, vc = [], [], [], []
        for r, (name, cls, rest) in enumerate(zip(self.df["name"], self.df["classes"],
                                                  [list(a) + list(b) + list(c) for a, b, c in
                                                   zip(self.df["staples"], self.df["pantry"], self.df["other"])])):
            tw = set(words(name))
            for c in cls:
                if words(c.replace("_", " "))[-1:] and words(c.replace("_", " "))[-1] in tw:
                    cr.append(r)
                    cc.append(self.cls_id[c])
            for i in rest:
                w = words(i)
                if w and w[-1] in tw:
                    vr.append(r)
                    vc.append(self.vid[i])
        n = len(self.df)
        self.Ct = sparse.csr_matrix((np.ones(len(cr), np.float32), (cr, cc)), shape=(n, len(self.classes)))
        self.At = sparse.csr_matrix((np.ones(len(vr), np.float32), (vr, vc)), shape=(n, len(self.vocab)))

    def _had(self, unit: str, h: np.ndarray, cov: np.ndarray) -> bool:
        return bool(h[self.cls_id[unit[6:]]]) if unit.startswith("class:") else bool(cov[self.vid[unit[2:]]])

    def sub_cover(self, h: np.ndarray, cov: np.ndarray):
        """For every ingredient the user lacks: the most frequent substitute the user has.
        Returns masks over classes / vocabulary and a dict unit -> substitute unit."""
        sc = np.zeros(len(self.classes), np.float32)
        sv = np.zeros(len(self.vocab), bool)
        use: dict[str, str] = {}
        for u, lst in self.subs.items():
            if self._had(u, h, cov):
                continue
            for s, _, _ in lst:
                if self._had(s, h, cov):
                    use[u] = s
                    if u.startswith("class:"):
                        sc[self.cls_id[u[6:]]] = 1
                    else:
                        sv[self.vid[u[2:]]] = True
                    break
        return sc, sv, use

    def has_tag(self, tag: str) -> np.ndarray:
        if tag not in self._tag_cache:
            self._tag_cache[tag] = np.array([tag in t for t in self.df["tags"]])
        return self._tag_cache[tag]

    @classmethod
    def from_files(cls, recipes_pkl: str | Path, staples_json: str | Path,
                   substitutes_json: str | Path | None = None) -> "RecipeIndex":
        lists = json.loads(Path(staples_json).read_text())
        index = cls(pd.read_pickle(recipes_pkl), lists["staples"], lists["pantry"], lists["classes"])
        if substitutes_json and Path(substitutes_json).exists():
            index.set_substitutes(json.loads(Path(substitutes_json).read_text()))
        return index

    def _have(self, products: list[str], staples: list[str] | None):
        """Split the user's products into detector classes and free-text extras; build coverage vectors."""
        h = np.zeros(len(self.classes), np.float32)
        cov = np.zeros(len(self.vocab), bool)
        for p in products:
            key = p.strip().lower().replace(" ", "_")
            if key in self.classes:
                h[self.classes.index(key)] = 1
            elif p.strip():
                pw = words(p)
                cov |= np.array([contains(w, pw) for w in self.vocab_words])
        for k in (self.staples + self.pantry if staples is None else staples):
            if k in self.keyword_hits:
                cov |= self.keyword_hits[k]
        return h, cov

    def counts(self, products: list[str], staples: list[str] | None = None):
        """Per recipe: number of missing ingredients and number of the user's detector classes used."""
        h, cov = self._have(products, staples)
        n_used = self.C @ h
        n_missing = (self.C @ (1 - h)) + (self.A @ (~cov).astype(np.float32))
        return n_missing.astype(int), n_used.astype(int), h, cov

    def excluded(self, items: list[str]) -> np.ndarray:
        """Recipes with any ingredient that contains one of the items, e.g. "mushroom" or "pork"."""
        cols = [j for j, w in enumerate(self.all_words) if any(contains(w, words(i)) for i in items if words(i))]
        if not cols:
            return np.zeros(len(self.df), bool)
        return np.asarray(self.F[:, cols].sum(axis=1)).ravel() > 0

    def _mask(self, n_missing, n_used, max_missing, min_used, kcal_range, min_protein_g, max_minutes,
              min_ingredients, exclude_tags=None, exclude_ingredients=None):
        df = self.df
        m = (n_missing <= max_missing) & (n_used >= min_used) & (df["n_ingredients"].to_numpy() >= min_ingredients)
        if kcal_range is not None:
            lo, hi = kcal_range
            m &= (df["kcal"].to_numpy() >= (lo or 0)) & (df["kcal"].to_numpy() <= (hi or np.inf))
        if min_protein_g is not None:
            m &= df["protein_g"].to_numpy() >= min_protein_g
        if max_minutes is not None:
            m &= df["minutes"].to_numpy() <= max_minutes
        for tag in exclude_tags or []:
            m &= ~self.has_tag(tag)
        if exclude_ingredients:
            m &= ~self.excluded(exclude_ingredients)
        return m

    def missing_items(self, row: int, h: np.ndarray, cov: np.ndarray) -> list[str]:
        r = self.df.iloc[row]
        miss = [c for c in r["classes"] if not h[self.cls_id[c]]]
        miss += [i for i in list(r["staples"]) + list(r["pantry"]) + list(r["other"]) if not cov[self.vid[i]]]
        return miss

    def _title_words(self, row: int) -> tuple[str, ...]:
        return words(self.df.at[row, "name"])

    def _is_main(self, row: int, item: str) -> bool:
        """The ingredient is named in the recipe title ("pork chops", "cheese omelet"): same rule as Ct / At."""
        head = words(item.replace("_", " "))[-1:]
        return bool(head) and head[0] in self._title_words(row)

    def ingredient_keys(self, row: int) -> list[str]:
        """For every ingredient string of the recipe: the name explain() uses for it.
        Strings of staples / pantry / other are kept; the rest belong to a detector class ("roma tomato" -> "tomato")."""
        r = self.df.iloc[row]
        ingr = list(r["ingredients"])
        rest = set(r["staples"]) | set(r["pantry"]) | set(r["other"])
        keys = {i: i for i in ingr if i in rest}
        left = [c for c in r["classes"]]
        for i in ingr:                                   # by words: "cherry tomatoes" contains "tomato"
            if i in keys:
                continue
            for c in left:
                if contains(words(i), words(c.replace("_", " "))):
                    keys[i] = c
                    left.remove(c)
                    break
        free = [i for i in ingr if i not in keys]        # synonyms ("scallions" -> green_onion): pair the leftovers
        if len(free) == len(left) == 1:
            keys[free[0]] = left[0]
        return [keys.get(i, i) for i in ingr]

    def explain(self, row: int, h: np.ndarray, cov: np.ndarray, cov_own: np.ndarray, use: dict[str, str]) -> dict:
        """What the recipe takes from the user's own products, what can be replaced and what to buy.
        cov_own: coverage by the user's products only (without the cabinet)."""
        r = self.df.iloc[row]
        used = [c for c in r["classes"] if h[self.cls_id[c]]]
        used += [i for i in list(r["pantry"]) + list(r["other"]) if cov_own[self.vid[i]]]
        buy, subs = [], []
        for m in self.missing_items(row, h, cov):
            s = use.get(unit_of(m, self.cls_id))
            if s and not self._is_main(row, m):
                subs.append((m, s.split(":", 1)[1]))
            else:
                buy.append(m)
        return {"used": used, "buy": buy, "subs": subs}

    def state(self, products: list[str], staples: list[str] | None, substitutions: bool = True):
        h, cov = self._have(products, staples)
        _, cov_own = self._have(products, [])
        sc, sv, use = self.sub_cover(h, cov) if substitutions else (None, None, {})
        return h, cov, cov_own, sc, sv, use

    def _purchases(self, products, staples, substitutions):
        st = self.state(products, staples, substitutions and bool(self.subs))
        h, cov, _, sc, sv, use = st
        n_used = (self.C @ h).astype(int)
        n_missing = ((self.C @ (1 - h)) + (self.A @ (~cov).astype(np.float32))).astype(int)
        if use:
            n_buy = ((self.C @ ((1 - h) * (1 - sc))) + (self.A @ ((~cov) & ~sv).astype(np.float32))).astype(int)
            # a replaceable ingredient named in the title is still a purchase: replacing it changes the dish
            n_buy += ((self.Ct @ ((1 - h) * sc)) + (self.At @ ((~cov) & sv).astype(np.float32))).astype(int)
        else:
            n_buy = n_missing
        return st, n_used, n_missing, n_buy

    def search(self, products: list[str], staples: list[str] | None = None, max_missing: int = 2,
               kcal_range: tuple[float | None, float | None] | None = None, min_protein_g: float | None = None,
               max_minutes: int | None = None, min_used: int = 1, min_ingredients: int = 3,
               exclude_tags: list[str] | None = None, exclude_ingredients: list[str] | None = None,
               top_k: int = 5, rank_by: np.ndarray | None = None, substitutions: bool = True,
               max_subs: int = 2, prefer_tags: list[str] | None = None) -> SearchResult:
        """staples=None means the user has every staple and pantry item.
        substitutions: an ingredient the user lacks but can replace (substitution graph) is not a purchase;
        such recipes still rank below recipes with everything at home; at most max_subs replacements per recipe.
        rank_by: optional per-recipe relevance (e.g. semantic similarity to the user's wish); when given,
        candidates are ranked by rank_by - 0.03 * purchases - 0.01 * substitutions instead of the default order."""
        (h, cov, cov_own, sc, sv, use), n_used, n_missing, n_buy = self._purchases(products, staples, substitutions)
        mask = self._mask(n_buy, n_used, max_missing, min_used, kcal_range, min_protein_g, max_minutes,
                          min_ingredients, exclude_tags, exclude_ingredients)
        mask &= (n_missing - n_buy) <= max_subs
        idx = np.flatnonzero(mask)
        n_sub = n_missing[idx] - n_buy[idx]
        # lexicographic: fewer purchases, fewer substitutions, more of the user's products, then rating (bayes in [1, 5])
        fit = np.zeros(len(idx))
        for tag in prefer_tags or []:          # the recipe fits the meal (main dish for dinner, ...)
            fit = np.maximum(fit, self.has_tag(tag)[idx])
        if rank_by is None:
            score = -100.0 * n_buy[idx] - 10.0 * n_sub + 5.0 * n_used[idx] + 6.0 * fit + self.bayes[idx]
        else:
            score = rank_by[idx] - 0.03 * n_buy[idx] - 0.01 * n_sub + 0.02 * fit
        order = np.argsort(-score, kind="stable")[:top_k]
        top = idx[order]
        out = self.df.iloc[top][["id", "name", "minutes", "n_ingredients", "ingredients", "kcal", "protein_g",
                                 "fat_g", "carbs_g", "rating", "n_ratings"]].copy()
        out["n_missing"], out["n_used"] = n_buy[top], n_used[top]
        ex = [self.explain(r, h, cov, cov_own, use) for r in top]
        out["missing"] = [e["buy"] for e in ex]
        out["substitutions"] = [e["subs"] for e in ex]
        out["used"] = [e["used"] for e in ex]
        out["score"] = score[order]
        out["row"] = top                    # position in self.df
        return SearchResult(out.reset_index(drop=True), len(idx), int((n_buy[idx] == 0).sum()))

    def shopping(self, products: list[str], staples: list[str] | None = None, top_k: int = 5,
                 substitutions: bool = True, **filters) -> pd.Series:
        """Which single purchase unlocks the most recipes (recipes missing exactly that one item)."""
        (h, cov, cov_own, sc, sv, use), n_used, n_missing, n_buy = self._purchases(products, staples, substitutions)
        mask = self._mask(n_buy, n_used, 1, filters.get("min_used", 1), filters.get("kcal_range"),
                          filters.get("min_protein_g"), filters.get("max_minutes"), filters.get("min_ingredients", 3),
                          filters.get("exclude_tags"), filters.get("exclude_ingredients"))
        one = np.flatnonzero(mask & (n_buy == 1) & ((n_missing - n_buy) <= 2))
        # the single purchase of each such recipe, without a Python loop over recipes
        lack_c, lack_v = (1 - h), (~cov).astype(np.float32)
        if use:
            buy_c = sparse.diags(lack_c * (1 - sc)) if sc is not None else sparse.diags(lack_c)
            buy_v = sparse.diags(lack_v * (~sv))
            cm = self.C[one] @ buy_c + self.Ct[one] @ sparse.diags(lack_c * sc)
            vm = self.A[one] @ buy_v + self.At[one] @ sparse.diags(lack_v * sv)
        else:
            cm, vm = self.C[one] @ sparse.diags(lack_c), self.A[one] @ sparse.diags(lack_v)
        cm, vm = sparse.csr_matrix(cm), sparse.csr_matrix(vm)
        items = [self.classes[j] for j in cm.nonzero()[1]] + [self.vocab[j] for j in vm.nonzero()[1]]
        return pd.Series(items, dtype=str).value_counts().head(top_k)
