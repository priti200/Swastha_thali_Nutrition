"""Portion nutrition with explicit sources and honest handling of missing values."""
import csv
import math
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

NUTRIENTS = ("kcal", "protein_g", "carbs_g", "fat_g")
COLUMNS = ("kcal_per_100g", "protein_g", "carbs_g", "fat_g")


def dish_key(name):
    return re.sub(r"[\s_-]+", "-", name.strip().casefold())


def nonnegative(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite nonnegative number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


class DishTable:
    """Nutrition is per 100 g of edible food in the state specified by its source."""
    def __init__(self, path: Path):
        self.rows, self.aliases = {}, {}
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"dish", *COLUMNS}.issubset(reader.fieldnames or []):
                raise ValueError("Nutrition table requires dish and all per-100g nutrient columns")
            for raw in reader:
                key = dish_key(raw["dish"])
                if not key or key in self.rows:
                    raise ValueError(f"Empty or duplicate dish: {raw['dish']}")
                row = dict(raw)
                for column in (*COLUMNS, "depth_cm", "density_g_cm3"):
                    value = raw.get(column, "")
                    row[column] = nonnegative(value, column) if value not in (None, "") else None
                row["source"] = raw.get("source") or "Legacy project estimate; not independently verified"
                row["status"] = raw.get("status") or "reference_estimate"
                self.rows[key] = row
                for alias in (raw.get("aliases") or "").split("|"):
                    if alias.strip():
                        alias_key = dish_key(alias)
                        if alias_key in self.aliases:
                            raise ValueError(f"Duplicate nutrition alias: {alias}")
                        self.aliases[alias_key] = key
        if any(key in self.rows and key != target for key, target in self.aliases.items()):
            raise ValueError("Nutrition alias collides with a dish name")

    def get(self, dish, resolve_aliases=True):
        key = dish_key(dish)
        return self.rows.get(self.aliases.get(key, key) if resolve_aliases else key)

    def nutrition(self, dish, grams):
        grams = nonnegative(grams, "grams")
        row = self.get(dish)
        return {name: (float((Decimal(str(row[column])) * Decimal(str(grams)) / 100)
                            .quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))
                       if row is not None and row[column] is not None else None)
                for name, column in zip(NUTRIENTS, COLUMNS)}

    def describe(self, dish):
        row = self.get(dish)
        if row is None or row["kcal_per_100g"] is None:
            return {"status": "missing", "reference_dish": None, "source": None}
        return {"status": row["status"], "reference_dish": row["dish"], "source": row["source"]}


def nutrition_summary(items):
    """A partial known subtotal must never masquerade as a complete meal total."""
    known, totals, coverage = {}, {}, {}
    for nutrient in ("grams", *NUTRIENTS):
        values = [item.get(nutrient) for item in items]
        present = [nonnegative(value, nutrient) for value in values if value is not None]
        known[nutrient] = round(sum(present), 1)
        totals[nutrient] = known[nutrient] if len(present) == len(items) else None
        coverage[nutrient] = {"known_items": len(present), "total_items": len(items),
                              "complete": len(present) == len(items)}
    return {"totals": totals, "known_totals": known, "nutrition_coverage": coverage}


def recalculate_result(result, table, weights=None):
    """Recalculate an existing pipeline JSON; optional index->measured grams overrides."""
    from copy import deepcopy
    result = deepcopy(result)
    items = result["items"]
    weights = {} if weights is None else weights
    valid_keys = {str(index) for index in range(len(items))}
    if not isinstance(weights, dict) or set(weights) - valid_keys:
        raise ValueError("Weights must map valid zero-based item indices (as strings) to grams")
    for index, item in enumerate(items):
        if str(index) in weights:
            item["grams"] = nonnegative(weights[str(index)], "grams")
            item["weight_source"] = "measured"
        else:
            item.setdefault("weight_source", "unspecified")
        item.update(table.nutrition(item["dish"], item["grams"]))
        item["nutrition"] = table.describe(item["dish"])
    result.update(nutrition_summary(items))
    return result


def recipe_row(recipe, ingredients):
    """Compute nutrition from retained edible ingredients and measured cooked yield."""
    cooked = nonnegative(recipe["cooked_weight_g"], "cooked_weight_g")
    if cooked <= 0 or not recipe["ingredients"] or not recipe["dish"].strip():
        raise ValueError("Recipe needs a dish, positive cooked yield and ingredients")
    totals = {column: 0.0 for column in COLUMNS}
    sources = set()
    for ingredient in recipe["ingredients"]:
        row = ingredients.get(ingredient["food"])
        if row is None:
            raise ValueError(f"Unknown recipe ingredient: {ingredient['food']}")
        grams = nonnegative(ingredient["grams"], "ingredient grams")
        sources.add(row["source"])
        for column in COLUMNS:
            if row[column] is None:
                totals[column] = None
            elif totals[column] is not None:
                totals[column] += row[column] * grams / 100
    return {"dish": recipe["dish"],
            **{column: round(value * 100 / cooked, 6) if value is not None else ""
               for column, value in totals.items()},
            "depth_cm": recipe.get("depth_cm", ""), "density_g_cm3": recipe.get("density_g_cm3", ""),
            "aliases": "|".join(recipe.get("aliases", [])), "status": "recipe_estimate",
            "source": f"Recipe: {recipe.get('source', 'user supplied')}; ingredients: " + "; ".join(sorted(sources))}
