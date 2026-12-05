"""Build a per-100g cooked dish table from ingredient nutrition and recipe yields."""
import argparse
import csv
import json
from pathlib import Path

from thali.nutrition import DishTable, dish_key, recipe_row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ingredients", required=True, help="ingredient nutrition CSV, in the state used in the recipe")
    ap.add_argument("--recipes", required=True, help="JSON list of recipes with ingredient grams and final cooked_weight_g")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ingredients = DishTable(Path(args.ingredients))
    recipes = json.loads(Path(args.recipes).read_text(encoding="utf-8-sig"))
    rows = [recipe_row(recipe, ingredients) for recipe in recipes]
    if not rows or len({dish_key(row['dish']) for row in rows}) != len(rows):
        raise ValueError("Recipes must contain distinct dish names and cannot be empty")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} cooked-dish profiles to {out}")


if __name__ == "__main__":
    main()
