"""Make a review page for the draft Amrita labels in data/amrita/reference_labels.csv.

Each food region is shown cropped, with its outline, next to the whole tray and the draft label.
Type or pick the right name, then press "Download reviewed labels" and run apply_review.py.

Usage:
  python -m label_review.make_sheet            # the rows marked check=yes (default)
  python -m label_review.make_sheet --all      # every labelled region
Output (git-ignored, holds the mess photos): data/amrita/review/label_check.html and its pictures.
"""
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "amrita"
OUT = DATA / "review"
FIELDS = ("tray_id", "image", "region", "draft_label", "your_label", "notes")


def known_names():
    """Names already used: Amrita draft labels, WED classes, and 'skip' for non-food regions."""
    names = {"skip"}
    with open(DATA / "reference_labels.csv", newline="", encoding="utf-8") as handle:
        names |= {row["label"] for row in csv.DictReader(handle) if row["label"]}
    head = np.load(ROOT / "data" / "recognition_head_round2.npz", allow_pickle=True)
    names |= {str(label) for label in head["labels"]}
    return sorted(names)


def outline(mask, width=4):
    edge = Image.fromarray(mask.astype(np.uint8) * 255)
    return (np.array(edge.filter(ImageFilter.MaxFilter(2 * width + 1))) > 0) & ~mask


def pictures(row, folder):
    """Save a close crop of the region and a small view of the whole tray; return their file names."""
    image = Image.open(DATA / "images" / f"{row['image']}.jpg").convert("RGB")
    mask = np.load(DATA / "masks" / f"{row['image']}.npz")["masks"][int(row["region"])]
    if mask.shape != (image.height, image.width):
        raise ValueError(f"{row['image']}: mask size {mask.shape} does not match the photo")
    pixels = np.array(image)
    pixels[outline(mask)] = (255, 230, 0)
    marked = Image.fromarray(pixels)
    ys, xs = np.where(mask)
    pad = 40
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0),
           min(xs.max() + pad, image.width), min(ys.max() + pad, image.height))
    crop = marked.crop(box)
    crop.thumbnail((360, 360))
    tray = marked.copy()
    ImageDraw.Draw(tray).rectangle(box, outline=(255, 0, 0), width=8)
    tray.thumbnail((240, 240))
    stem = f"{row['image']}_r{row['region']}"
    crop.save(folder / f"{stem}_crop.jpg", quality=88)
    tray.save(folder / f"{stem}_tray.jpg", quality=80)
    return f"{folder.name}/{stem}_crop.jpg", f"{folder.name}/{stem}_tray.jpg"


def page(cards, names):
    rows = []
    for number, card in enumerate(cards, 1):
        row = card["row"]
        rows.append(f"""
<div class="card" data-key="{html.escape(card['key'])}">
  <div class="pics"><img src="{card['crop']}" alt="region"><img src="{card['tray']}" alt="tray"></div>
  <div class="info">
    <b>{number}. Tray {html.escape(row['tray_id'])}</b>, region {row['region']}<br>
    <span class="muted">{html.escape(row['image'])} &middot; model's first guess: {html.escape(row['suggested_dish'])}</span><br>
    Draft label: <b>{html.escape(row['label'])}</b><br>
    <label>Right name <input list="names" value="{html.escape(row['label'])}" class="label"></label>
    <button type="button" class="ok">Draft is right</button><br>
    <label>Notes <input class="notes" placeholder="optional"></label>
  </div>
</div>""")
    options = "".join(f'<option value="{html.escape(n)}">' for n in names)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Amrita label review</title>
<style>
body{{font:15px system-ui,sans-serif;margin:24px;max-width:960px;color:#222}}
.card{{display:flex;gap:16px;border:1px solid #ccc;border-radius:8px;padding:12px;margin:12px 0}}
.card.done{{border-color:#2a7;background:#f3fbf6}}
.pics{{display:flex;gap:8px;align-items:flex-start}} img{{border-radius:4px}}
.info{{line-height:1.9}} .muted{{color:#666;font-size:13px}} input{{font-size:15px;padding:2px 6px}}
#bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd}}
</style></head><body>
<h1>Amrita label review</h1>
<p>Yellow outline: the region to name. Red box: where it sits on the tray. Use <b>skip</b> for anything
that is not food (cup rims, cutlery, the tray itself). New names are allowed; keep them lower case with hyphens.</p>
<div id="bar"><span id="count"></span> <button type="button" id="save">Download reviewed labels</button></div>
<datalist id="names">{options}</datalist>
{''.join(rows)}
<script>
const cards=[...document.querySelectorAll('.card')];
const key='amrita-review';
const saved=JSON.parse(localStorage.getItem(key)||'{{}}');
function update(){{
  let done=0; const store={{}};
  cards.forEach(c=>{{const s=c.dataset.key, l=c.querySelector('.label').value.trim(), n=c.querySelector('.notes').value;
    if(c.classList.contains('done')) done++; store[s]={{l,n,d:c.classList.contains('done')}};}});
  localStorage.setItem(key,JSON.stringify(store));
  document.getElementById('count').textContent=done+' of '+cards.length+' confirmed';
}}
cards.forEach(c=>{{
  const s=saved[c.dataset.key];
  if(s){{c.querySelector('.label').value=s.l; c.querySelector('.notes').value=s.n; if(s.d) c.classList.add('done');}}
  c.querySelector('.ok').onclick=()=>{{c.classList.add('done'); update();}};
  c.querySelector('.label').oninput=()=>{{c.classList.add('done'); update();}};
  c.querySelector('.notes').oninput=update;
}});
update();
document.getElementById('save').onclick=()=>{{
  const q=v=>'"'+String(v).replace(/"/g,'""')+'"';
  const lines=[{json.dumps(",".join(FIELDS))}];
  cards.forEach(c=>{{const [tray,image,region,draft]=JSON.parse(c.dataset.key);
    const mine=c.classList.contains('done')?c.querySelector('.label').value.trim():'';
    lines.push([tray,image,region,draft,mine,c.querySelector('.notes').value].map(q).join(','));}});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([lines.join('\\n')+'\\n'],{{type:'text/csv'}}));
  a.download='label_review.csv'; a.click();
}};
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="every labelled region, not just check=yes")
    args = parser.parse_args()
    with open(DATA / "reference_labels.csv", newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if args.all or r["check"] == "yes"]
    folder = OUT / "label_check"
    folder.mkdir(parents=True, exist_ok=True)
    cards = []
    for row in rows:
        crop, tray = pictures(row, folder)
        key = json.dumps([row["tray_id"], row["image"], row["region"], row["label"]])
        cards.append({"row": row, "crop": crop, "tray": tray, "key": key})
    target = OUT / "label_check.html"
    target.write_text(page(cards, known_names()), encoding="utf-8")
    print(f"{len(cards)} regions -> {target}")


if __name__ == "__main__":
    main()
