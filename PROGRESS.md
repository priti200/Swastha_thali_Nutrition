# Project Progress — Thali Dish, Weight & Nutrition Estimation

_Last updated: 2026-11-06_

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
- **Verified all 1,394 WED plates** align correctly (image ↔ mask ↔ weight). A visual check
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
