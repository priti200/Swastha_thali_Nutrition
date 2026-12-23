"""Build data/nutrition_plus.csv: five nutrients (with fibre) for every WED and Amrita dish.

Each dish in nutrition_plus/dish_sources.csv takes its values from one place:
  indb    - one recipe from the Indian Nutrient Databank (per 100 g of cooked recipe)
  legacy  - the row of the same name in data/dish_table.csv (no fibre unless fibre_extra.csv has it)
  external - a row of nutrition_plus/external_values.csv (a food label or USDA record, with its source)
  missing - no reliable source found; every nutrient stays blank

A chosen INDB recipe is refused if it fails either check below, so a bad entry cannot slip in:
  * its energy differs from 4*protein + 4*carbs + 9*fat by more than 15%
  * it has more than 35 g fat per 100 g (frying oil counted as eaten)

Usage:
  python -m nutrition_plus.build_table --indb path/to/INDB.xlsx
INDB: Vijayakumar et al. 2024, https://github.com/lindsayjaacks/Indian-Nutrient-Databank-INDB-
(the repository states no licence: confirm the terms before publishing the derived table).
"""
import argparse
import csv
from pathlib import Path

from thali.nutrition import DishTable, dish_key

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIELDS = ("dish", "aliases", "kcal_per_100g", "protein_g", "carbs_g", "fat_g", "fibre_g",
          "source", "ref", "match", "status", "note")
INDB_COLUMNS = {"kcal_per_100g": "energy_kcal", "protein_g": "protein_g", "carbs_g": "carb_g",
                "fat_g": "fat_g", "fibre_g": "fibre_g"}
MAX_ENERGY_GAP = 0.15
MAX_FAT_G = 35.0


def energy_gap(row):
    """Relative gap between stated energy and energy from protein, carbs and fat."""
    computed = 4 * row["protein_g"] + 4 * row["carbs_g"] + 9 * row["fat_g"]
    return abs(computed - row["kcal_per_100g"]) / max(row["kcal_per_100g"], 1.0)


def external_problems(row):
    """Looser check for label and USDA values: carbs there include fibre, which gives about 2 kcal/g."""
    fibre = row["fibre_g"] or 0.0
    computed = 4 * row["protein_g"] + 4 * (row["carbs_g"] - fibre) + 9 * row["fat_g"] + 2 * fibre
    gap = abs(computed - row["kcal_per_100g"]) / max(row["kcal_per_100g"], 1.0)
    return [f"energy does not match protein, carbs, fat and fibre ({gap:.0%} gap)"] if gap > MAX_ENERGY_GAP else []


def indb_problems(row):
    problems = []
    if energy_gap(row) > MAX_ENERGY_GAP:
        problems.append(f"energy does not match protein, carbs and fat ({energy_gap(row):.0%} gap)")
    if row["fat_g"] > MAX_FAT_G:
        problems.append(f"{row['fat_g']:.1f} g fat per 100 g, likely frying oil counted as eaten")
    return problems


def load_indb(path):
    from openpyxl import load_workbook
    sheet = load_workbook(path, read_only=True).worksheets[0]
    rows = sheet.iter_rows(values_only=True)
    header = next(rows)
    index = {name: header.index(name) for name in ("food_code", "food_name", *INDB_COLUMNS.values())}
    table = {}
    for raw in rows:
        if not raw[index["food_code"]]:
            continue
        table[raw[index["food_code"]]] = {
            "name": raw[index["food_name"]].strip(),
            **{ours: float(raw[index[theirs]] or 0) for ours, theirs in INDB_COLUMNS.items()}}
    return table


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def build(indb, sources, legacy, fibre_extra, external=None):
    external = external or {}
    out, seen = [], set()
    for spec in sources:
        names = [spec["dish"], *filter(None, spec["aliases"].split("|"))]
        for name in names:
            if dish_key(name) in seen:
                raise ValueError(f"Dish or alias listed twice: {name}")
            seen.add(dish_key(name))
        row = {"dish": spec["dish"], "aliases": spec["aliases"], "ref": spec["ref"],
               "match": spec["match"], "note": spec["note"]}
        if spec["source"] == "indb":
            entry = indb.get(spec["ref"])
            if entry is None:
                raise ValueError(f"{spec['dish']}: INDB code {spec['ref']} not found")
            problems = indb_problems(entry)
            if problems:
                raise ValueError(f"{spec['dish']}: INDB {spec['ref']} refused: " + "; ".join(problems))
            row.update({key: round(entry[key], 2) for key in INDB_COLUMNS})
            row["source"] = f"INDB {spec['ref']} {entry['name']}"
            row["status"] = "needs_check"
        elif spec["source"] == "legacy":
            old = legacy.get(spec["ref"], resolve_aliases=False)
            if old is None:
                raise ValueError(f"{spec['dish']}: no row {spec['ref']} in data/dish_table.csv")
            row.update({key: old[key] for key in ("kcal_per_100g", "protein_g", "carbs_g", "fat_g")})
            extra = fibre_extra.get(dish_key(spec["dish"]))
            row["fibre_g"] = float(extra["fibre_g"]) if extra else None
            row["source"] = f"Old table row {spec['ref']}: {old['source']}"
            if extra:
                row["source"] += f" | fibre: {extra['source']}"
            row["status"] = "needs_check"
        elif spec["source"] == "external":
            entry = external.get(dish_key(spec["ref"]))
            if entry is None:
                raise ValueError(f"{spec['dish']}: no row {spec['ref']} in external_values.csv")
            values = {key: float(entry[key]) for key in INDB_COLUMNS}
            problems = external_problems(values)
            if problems:
                raise ValueError(f"{spec['dish']}: external value refused: " + "; ".join(problems))
            row.update(values)
            row["source"], row["status"] = entry["source"], "needs_check"
        elif spec["source"] == "missing":
            row.update({key: None for key in INDB_COLUMNS})
            row["source"], row["status"] = "", "missing"
        else:
            raise ValueError(f"{spec['dish']}: unknown source {spec['source']}")
        out.append(row)
    return out


def compare(rows, legacy):
    """Old vs new kcal per 100 g, for dishes whose old row resolves to a different value."""
    changes = []
    for row in rows:
        old = legacy.get(row["dish"])
        if old is None or row["kcal_per_100g"] is None or old["kcal_per_100g"] is None:
            continue
        if abs(old["kcal_per_100g"] - row["kcal_per_100g"]) >= 0.5:
            changes.append((row["dish"], old["dish"], old["kcal_per_100g"], row["kcal_per_100g"]))
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--indb", required=True, type=Path, help="INDB.xlsx from the INDB repository")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "nutrition_plus.csv")
    args = parser.parse_args()

    legacy = DishTable(ROOT / "data" / "dish_table.csv")
    fibre_extra = {dish_key(r["dish"]): r for r in read_csv(HERE / "fibre_extra.csv")}
    external = {dish_key(r["dish"]): r for r in read_csv(HERE / "external_values.csv")}
    rows = build(load_indb(args.indb), read_csv(HERE / "dish_sources.csv"), legacy, fibre_extra, external)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row[key] for key in FIELDS})

    have = lambda key: sum(row[key] is not None for row in rows)
    print(f"wrote {len(rows)} dishes to {args.out}")
    print(f"  with energy: {have('kcal_per_100g')}, with fibre: {have('fibre_g')}, "
          f"missing: {sum(row['status'] == 'missing' for row in rows)}")
    for dish, old_dish, old, new in compare(rows, legacy):
        print(f"  changed: {dish} {old:g} -> {new:g} kcal/100 g (old row: {old_dish})")


if __name__ == "__main__":
    main()
