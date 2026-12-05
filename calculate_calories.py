"""Calculate calories/macros from saved pipeline items, optionally using measured grams."""
import argparse
import json
from pathlib import Path

from thali.nutrition import DishTable, recalculate_result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="pipeline result JSON")
    ap.add_argument("--table", default="data/dish_table.csv")
    ap.add_argument("--weights", help='JSON file mapping item indices to measured grams, e.g. {"0":150}')
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    result = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    weights = json.loads(Path(args.weights).read_text(encoding="utf-8-sig")) if args.weights else None
    result = recalculate_result(result, DishTable(Path(args.table)), weights)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    kcal = result["totals"]["kcal"]
    print(f"Estimated total: {kcal} kcal" if kcal is not None else
          f"Incomplete nutrition data; known subtotal: {result['known_totals']['kcal']} kcal")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
