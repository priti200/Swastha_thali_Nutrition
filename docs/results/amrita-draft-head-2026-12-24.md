# Draft Amrita recognition head (24 December 2026)

**DRAFT: trained on unreviewed labels.** The Amrita labels in `data/amrita/labels.csv`
are draft labels (118 drawn by hand, the rest copied to matching regions in other
photos of the same tray). Replace this head after the label review.

## What was trained

`train_amrita_head.py` (unchanged) fitted the DINOv2 linear head on the WED training
prototypes plus 863 labelled Amrita regions (skip regions excluded), with each Amrita
region weighted 10x. The result has 57 dish classes: the 41 WED dishes plus the Amrita
mess dishes (idli, chana, tea, milk, porridge, sweet corn and others).

- Head: `data/recognition_head_amrita_draft.npz` (not committed)
- Config: `config.amrita_draft.yaml` (same as `config.yaml` except the head)
- Report: `outputs/amrita_head_draft_evaluation.json`

## Test: leave one meal session out

Each of the 8 sessions was held out in turn; the head was trained on WED plus the
other sessions. Only 9 dishes appear in two or more sessions, so only they can be
tested. The other 18 (including idli, chana, tea, milk, paneer, sweet corn) appear in
one session and have **no test result**.

| Dish | Regions | WED-only head | Draft Amrita head |
|---|---:|---:|---:|
| salad | 276 | 57% | 100% |
| curd | 89 | 70% | 79% |
| kofta-curry | 68 | 49% | 21% |
| phulka | 47 | 100% | 100% |
| porridge | 45 | 0% | 100% |
| sambar | 45 | 0% | 47% |
| tomato-soup | 31 | 0% | 13% |
| rajma | 29 | 62% | 31% |
| non-spicy-dal | 21 | 81% | 86% |
| **All 9 dishes** | 651 | 51% | **77%** |
| **Without salad** | 375 | 47% | **61%** |

Salad is 42% of the regions, so the without-salad row is the fairer summary.

The gain comes from dishes WED does not have (porridge, sambar). The gravies got
worse or stayed poor: kofta curry, rajma, sambar and tomato soup are mostly confused
with each other or with dal (kofta-curry to dal 30 times, sambar to rajma 20, rajma to
sambar 18). Each gravy was seen at only 2-3 meals, which is too few servings to
separate red-brown gravies that look alike in a steel bowl. The menu hint and the
one-tap check are the right help for these.

## Demo in the hybrid

On tray T10 (idli, chana, sambar, porridge, milk, curd), the WED-only model could not
name four of the six menu dishes and asked about 6 of 8 regions. The draft head named
them all with high confidence and asked about 1 region. **This tray was in the
training data**, so the demo shows the setup works, not that the model generalises.

```powershell
python -m hybrid.run --image data/amrita/images/IMG_20260416_073044.jpg --config config.amrita_draft.yaml --menu "idli, sambar, chana, porridge, milk, curd" --ask-below 0.7
python train_amrita_head.py --out data/recognition_head_amrita_draft.npz --report outputs/amrita_head_draft_evaluation.json
```

## Next

1. Review the 30 flagged labels, retrain, and repeat this test.
2. Photograph more meals so every dish appears at 3 or more sessions; until then the
   18 single-session dishes cannot be tested.
