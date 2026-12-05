# Project Progress — Thali Dish, Weight & Nutrition Estimation

_Last updated: 2026-11-30_

## Calorie calculation and nutrition references (30 November 2026)

Added a dedicated nutrition module, normalized dish aliases, explicit source
metadata, measured-weight recalculation, and a recipe-to-cooked-nutrition CSV
builder. Both recognition paths use the same calculation. The table now covers
all 41 recognized dishes with 11 food reference estimates and 30 category
estimates, following the user's choice to use labeled reference values for now.
The selected reference and provenance are exposed for each item; generic
category matches are not presented as measured recipes.

Fixed meal totals that previously treated missing nutrition as zero. Unknown
totals are now null and a separate known subtotal and coverage are reported.
The original generic nutrition figures remain marked as unverified legacy
estimates. See `docs/results/nutrition-coverage-2026-11-30.json` for every mapping.
Thirty-four tests pass. Weight estimates remain geometric and neither gram nor
calorie accuracy has been validated; measured portion overrides are supported
without rerunning the vision pipeline.

Verified the complete colour/texture pipeline on `data/samples/thali_01.jpg`
with outputs under `outputs/ct_calories_smoke/`. Verified measured-weight
recalculation (150 g reference rice plus 100 g reference dal gives 305 kcal)
and recipe CSV generation using a small illustrative mixture. These are
software smoke checks, not accuracy measurements against a weighed meal.

## Colour/texture recognition integration (30 November 2026)

Implemented manifest-validated, plate-disjoint crop training with cross-entropy
and supervised contrastive loss, checkpoint loading, and the `ct_vit` pipeline
mode. `config.ct_vit.yaml` runs the checkpoint's classifier directly and returns
normalised embeddings. The evaluator accepts this model and rejects evaluation
plates used for either training or checkpoint selection.

Completed 20 epochs of ImageNet-initialised ViT-Small training on 2,862 crops
from 146 WED training plates, reserving 947 crops from 37 other training plates
for validation. All 41 dishes are represented in training. Best validation crop
accuracy was **94.51% at epoch 16**. The local checkpoint is
`checkpoints/ct_vit/best.pt`; split provenance and epoch history are alongside it.
Checkpoints remain excluded from Git. Twenty-four automated tests pass,
including feature extraction, training gradients, checkpoint round trips,
pipeline routing and evaluation leakage checks.

On the same 12 development plates (138 dishes), the integrated colour/texture
model scored **77.03% F1 (114 correct)** versus **78.38% (116 correct)** for
DINOv2 plus its linear head. Localization was unchanged at 89.13% recall.
The new model is selectable with `config.ct_vit.yaml`; the stronger measured
baseline remains the default. No final test-set result or channel-ablation
improvement is claimed. See the
[training and integration report](docs/results/evaluation-ct-vit-2026-11-30.md).

## Latest: supervised recognition head (28 November 2026)

Rebuilt the documented 3,809-crop / 183-plate diverse prototype bank from WED
training data, verifying that none of the reserved evaluation plates contributed
crops. Trained a small linear classifier over DINOv2 embeddings and integrated
it as an optional classifier mode; the existing kNN path remains available.

On the 12 development plates, linear-head F1 was **78.4%** vs **74.3%** for the
nine-neighbour baseline (116 vs 110 correctly named/localized dishes). On the
previously reported 36-plate / 407-dish test subset, it reached **75.3% F1** vs
**71.7%**, with 335 vs 319 correct dishes and unchanged localization recall
(87.96%). This is a repeat comparison on a reused test subset, not a new
independent holdout. The default config now uses the linear head; `config.round2.yaml`
preserves the prior kNN configuration.

Per-dish development analysis still shows weak classes with small support,
notably Papaya (2 ground-truth dishes), salad (12), and veg-pulao (1); most common
localized confusions include tomato-pappu/non-spicy-dal and veg-pulao/steamed-rice.
These class-specific estimates are noisy and need more labeled validation data.
See the [linear-head evaluation](docs/results/evaluation-linear-2026-11-28.md).

## Earlier: recognition improvement (17 November 2026)

Expanded the prototype bank from 1,025 crops / 52 plates to **3,809 crops / 183
plates**, sampling across plates before adding repeated views. Selected nine
neighbours and mask NMS at 0.50 using only the 12 development plates.

Reserved 36 additional plates absent from the original prototypes, excluded all
their views from the expanded bank, and compared both configurations on one view
per plate. On these **401 dishes**, precision rose **59.0% to 66.8%**, recall
**68.6% to 77.3%**, and F1 **63.4% to 71.7%** (275 to 310 correct dishes).

The frozen new configuration also improved the previously reported 36-plate /
407-dish set: **55.6% to 66.1% precision**, **65.1% to 77.1% recall**, and
**60.0% to 71.2% F1** (265 to 314 correct). This second comparison reuses the
earlier test set and is not an additional fresh holdout.

The tested kNN configuration is retained as `config.round2.yaml`. Eleven tests
passed at that stage. Weight/nutrition and the proposed colour/texture ViT remain
unvalidated. See the
[round-two report](docs/results/evaluation-round2-2026-11-17.md).

## Earlier: measured detection improvement (17 November 2026)

Built training-only prototypes (1,025 crops, 41 dishes), added a repeatable
one-to-one mask/label evaluator, and tuned detection on 12 development plates.
The first generic-food/plate-containment revision reduced recall and was rejected.
Separate bowl and broad-food prompts with a 0.25 confidence threshold performed
best on development F1 and were frozen before the final evaluation.

On **36 separate held-out WED plates, 407 annotated dishes**, original vs new
results were **54.0% vs 55.6% precision**, **13.3% vs 65.1% recall**, and
**21.3% vs 60.0% F1**. Correctly named and segmented dishes rose from **54 to 265**.
A correct prediction requires dish-name agreement and mask IoU >= 0.50; these
figures are not directly comparable with the earlier six-image sanity check.

That round's configuration is retained as `config.round1.yaml`; the original is
`config.baseline.yaml`. Five evaluator tests passed at that stage. The training loop also
uses final partial batches/accumulation groups, but no SegFormer retraining was
performed in this experiment. Weight and nutrition accuracy remain unvalidated.
See [full evaluation](docs/results/evaluation-2026-11-17.md).

The sections below describe progress recorded before this latest experiment.

A running record of what has been built, what was measured, and what comes next.
For how to run the code see [README.md](README.md).

---

## 1. Goal

From a single photo of a thali, identify each dish, estimate its weight in grams, and
report calories / nutrition. The pipeline has four stages:

```
image ─► segmentation ─► dish recognition ─► weight estimation ─► calorie lookup
```

The project's novel contribution is a **colour- and texture-aware Vision Transformer**
for the recognition stage.

---

## 2. What has been done

### Phase 1 — Understanding the method
- Analysed the proposal and architecture diagram; mapped the four pipeline stages.
- Decided to build the pipeline first, while the Amrita mess dataset is being collected.

### Phase 2 — Pipeline scaffold
Built a modular codebase where each stage can be swapped out independently:

| Stage | Implementation | File |
|---|---|---|
| Segmentation | GroundedSAM2 (GroundingDINO boxes → SAM2 masks) | `thali/segmentation.py` |
| Recognition | DINOv2 encoder + kNN prototype matching | `thali/matching.py` |
| Weight | Geometric placeholder (area × depth × density) | `thali/estimation.py` |
| Calories | Dish lookup table | `data/dish_table.csv` |
| Colour/texture ViT | Architecture coded (RGB + HSV + Gabor → ViT-Small) | `thali/ct_vit.py` |

- Added 12 sample thali images (Wikimedia Commons) for smoke tests.
- Set up the environment (venv, PyTorch + CUDA, transformers, SAM2).

### Phase 3 — First run & analysis
- Ran the pipeline end-to-end on the samples. It worked, but found only **0–4 dishes per
  plate** and mislabelled many.
- Diagnosed the cause: GroundingDINO does not recognise Indian dish names, so its
  confidence falls below threshold. Documented with evidence and fixes in the README.
- Initialised the Git repository and pushed to GitHub.

### Phase 4 — Real training data (key unlock)
Found and integrated the **IIIT Hyderabad Indian Thali dataset**:

| Part | Contents | Use |
|---|---|---|
| **ITD** | 7,898 images with dense dish masks (train 6,311 / test 1,587) | Segmentation + classifier |
| **WED** | 1,394 images with masks **and** gram weights (282 plates, 3,279 weighed dishes) | Weight network |

- Retrieved the gram weights and label names from the authors' GitHub (not in the archives).
- Wrote dataset loaders (`thali/thali_data.py`) and a visual check (`inspect_datasets.py`).
- **Verified all 1,394 WED images** align correctly (image ↔ mask ↔ weight). A visual check
  confirmed masks sit exactly on the right food (e.g. rice 254 g, curd 177 g, papad 6 g).

### Phase 5 — Measuring the pipeline on real data
- Built kNN prototypes from the dataset (1,025 crops across 41 dishes).
- Ran the full pipeline on 6 held-out test plates and compared to ground truth.

### Phase 6 — Training a proper segmentation model (in progress)
- Built a SegFormer training setup on ITD masks: dataset loader, training loop, mIoU
  evaluation (`train_segmentation.py`, `thali/seg_dataset.py`).
- Chose HuggingFace SegFormer-B0 over the paper's MMSegmentation (installs cleanly on
  Windows, fits the 6 GB laptop GPU, same architecture family).
- Launched a ~20-epoch run on the RTX 3050 (~7 h, batch 8, 512 px).

---

## 3. Results so far

Measured on **6 held-out WED test plates** (small sanity-check sample, not a final benchmark):

| Metric | Result | Interpretation |
|---|---|---|
| **Precision** | **86%** (12/14) | When a dish is detected, it is named correctly 86% of the time — recognition is solid |
| **Recall** | **17%** (12/69) | Only 12 of 69 dishes are found — detection is the bottleneck |

**Conclusion:** recognition (DINOv2 + kNN prototypes) works well; the limiting factor is
**detection** — GroundingDINO's zero-shot prompt fires on only 2–5 regions per plate. This
is the motivation for Phase 6.

Segmentation training (SegFormer-B0 on ITD, 51 classes) is underway; epoch 1 reached
pixel accuracy 0.89 with dish mIoU still climbing. Final metrics to follow.

---

## 4. Next steps

1. **Finish segmentation training** and evaluate dish mIoU on the full ITD test set (1,587 images).
2. **Plug the trained model into the pipeline** to replace GroundingDINO + SAM2, then
   re-measure recall on the held-out plates (the key number expected to jump from 17%).
3. **Build the nutrition table** for all dataset dishes, cross-checked against IFCT 2017 / INDB.
4. **Train the weight-estimation network** on WED (image + mask + gram weight).
5. **Train the colour/texture-aware ViT** (the project's main contribution) and compare it
   with the DINOv2 baseline on dish recognition.
6. **Fine-tune on Amrita mess data** once collected.

---

## 5. Open questions / dependencies

- **Amrita dataset:** status of collection, and whether it will include **weighed portions**
  per dish (needed to train/fine-tune the weight network).
- **Dish list:** the dishes served in the Amrita mess, to set up prototypes and the nutrition table.
- **Compute:** access to a GPU server for larger training runs (laptop handles B0, not larger models).
- **Dataset licence:** the IIIT dataset page states no licence — confirm usage terms with the
  authors before any publication.

---

## 6. References

- IIIT Thali dataset & paper — https://cvit.iiit.ac.in/research/projects/cvit-projects/indian_thali
- Dataset code — https://github.com/yasharora102/Indian_Thali_ICVGIP2025
- SegFormer — Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation", NeurIPS 2021
- IFCT 2017 — Indian Food Composition Tables, NIN
