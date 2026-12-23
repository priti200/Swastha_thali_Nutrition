"""Run the hybrid pipeline on one photo or a folder.

    python -m hybrid.run --image data/samples/thali1.jpg
    python -m hybrid.run --image photo.jpg --menu "phulka, dal, steamed-rice, curd, salad"
    python -m hybrid.run --image photo.jpg --menu-file menu.txt --answers '{"2": "sambar", "4": "not-food"}'

Dishes the model is unsure about are listed with three choices; --answers applies the user's
picks (item number -> dish name, or "not-food"). Results are saved as JSON.
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from .decide import ASK_BELOW
from .pipeline import HybridPipeline, confirm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NUTRIENTS = ("kcal", "protein_g", "carbs_g", "fat_g", "fibre_g")


def read_menu(args):
    text = args.menu or (Path(args.menu_file).read_text(encoding="utf-8") if args.menu_file else "")
    return [name.strip() for name in text.replace("\n", ",").split(",") if name.strip()]


def show(name, result):
    fmt = lambda v, w, d=1: f"{v:>{w}.{d}f}" if v is not None else f"{'-':>{w}}"
    print(f"\n{name}")
    if result["menu_not_in_model"]:
        print("  menu dishes the model cannot recognise yet:", ", ".join(result["menu_not_in_model"]))
    print(f"  {'#':>2} {'dish':<20}{'conf':>6}{'grams':>7}{'kcal':>7}{'prot':>6}{'carb':>6}{'fat':>6}{'fibre':>6}  status")
    for i, item in enumerate(result["items"]):
        n = item["nutrition"]
        print(f"  {i:>2} {item['dish'][:20]:<20}{item['confidence']:>6.2f}{item['grams']:>7.0f}{fmt(n['kcal'], 7, 0)}"
              + "".join(fmt(n[k], 6) for k in NUTRIENTS[1:]) + f"  {item['status']}")
        if item["status"] == "ask":
            print("     choose: " + " | ".join(f"{c['dish']} ({c['p']:.0%})" for c in item["choices"]) + " | other")
    t = result["totals"]
    print(f"  {'':>2} {'TOTAL':<33}{fmt(t['kcal'], 7, 0)}" + "".join(fmt(t[k], 6) for k in NUTRIENTS[1:]))
    missing = {k: v for k, v in result["missing"].items() if v}
    if missing:
        print("  no value for: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in missing.items()))
    if result["unconfirmed_items"]:
        print(f"  {len(result['unconfirmed_items'])} dish(es) still to confirm; totals use the model's best guess")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--menu", help="comma-separated dish names for this meal")
    ap.add_argument("--menu-file", help="text file, one dish per line or comma-separated")
    ap.add_argument("--answers", help='JSON: {"item number": "dish" or "not-food"}')
    ap.add_argument("--ask-below", type=float, default=ASK_BELOW,
                    help="ask the user when the best guess is below this probability (0.7 suited Amrita drafts)")
    ap.add_argument("--out", default="outputs/hybrid")
    args = ap.parse_args()

    src = Path(args.image)
    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS) if src.is_dir() else [src]
    if args.answers and len(paths) != 1:
        raise SystemExit("--answers applies to a single photo")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hp = HybridPipeline.from_config(args.config, ask_below=args.ask_below)
    menu = read_menu(args)
    for path in paths:
        result = hp.run(Image.open(path), menu=menu)
        result.pop("segments")
        if args.answers:
            result = confirm(result, json.loads(args.answers), hp.table)
        show(path.name, result)
        (out / f"{path.stem}_hybrid.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nResults written to {out.resolve()}")


if __name__ == "__main__":
    main()
