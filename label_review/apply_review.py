"""Write reviewed names from label_review.csv back into data/amrita/reference_labels.csv.

Only rows with a name in "your_label" change; their "check" becomes "reviewed". A row whose draft
label no longer matches the sheet (edited since the page was made) is refused, so nothing is overwritten
by an old page. Names not seen before are allowed but listed, so typos can be caught.

Usage:
  python -m label_review.apply_review path/to/label_review.csv [--dry-run]
"""
import argparse
import csv
import re
from pathlib import Path

from label_review.make_sheet import DATA, known_names

NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def apply(labels, review, names):
    """Return (updated label rows, list of changes, list of new names). Raises on any bad row."""
    index = {(r["tray_id"], r["image"], r["region"]): r for r in labels}
    changes, new_names = [], set()
    for item in review:
        mine = item["your_label"].strip()
        if not mine:
            continue
        key = (item["tray_id"], item["image"], item["region"])
        row = index.get(key)
        if row is None:
            raise ValueError(f"No such region in reference_labels.csv: {key}")
        if row["label"] != item["draft_label"]:
            raise ValueError(f"{key}: label is now {row['label']!r}, review page showed {item['draft_label']!r}; "
                             "make a new page")
        if not NAME.match(mine):
            raise ValueError(f"{key}: {mine!r} is not lower case with hyphens")
        if mine not in names:
            new_names.add(mine)
        if mine != row["label"]:
            changes.append((key, row["label"], mine))
        row["label"], row["check"] = mine, "reviewed"
    return labels, changes, sorted(new_names)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("review", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="show the changes without saving")
    args = parser.parse_args()
    path = DATA / "reference_labels.csv"
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, labels = reader.fieldnames, list(reader)
    with open(args.review, newline="", encoding="utf-8-sig") as handle:
        review = list(csv.DictReader(handle))
    labels, changes, new_names = apply(labels, review, set(known_names()))
    confirmed = sum(1 for r in review if r["your_label"].strip())
    print(f"{confirmed} regions reviewed, {len(changes)} names changed")
    for key, old, new in changes:
        print(f"  {key[0]} {key[1]} region {key[2]}: {old} -> {new}")
    if new_names:
        print("new names (check spelling):", ", ".join(new_names))
    if args.dry_run:
        print("dry run: nothing saved")
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(labels)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
