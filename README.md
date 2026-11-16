# Thali Dish, Weight & Nutrition Estimation Pipeline

## Latest measured results (17 November 2026)

The default uses separate bowl/food localization prompts and **3,809 diverse
training crops from 183 plates**, with nine-neighbour DINOv2/kNN recognition.
On the same **36-plate WED test subset (407 dishes)** used for earlier reporting:

| Metric | Original pipeline | Previous default | New default |
|---|---:|---:|---:|
| Precision | 54.0% | 55.6% | **66.1%** |
| Recall | 13.3% | 65.1% | **77.1%** |
| F1 | 21.3% | 60.0% | **71.2%** |
| Correctly named and segmented dishes | 54 | 265 | **314** |

A correct result requires the right dish name and mask IoU >= 0.50. Selection
used 12 development plates. The latest change was also verified on **36 newly
reserved plates (401 dishes)** excluded from both prototype banks: F1 increased
from **63.4% to 71.7%**, precision from 59.0% to 66.8%, and recall from 68.6% to
77.3%. Inference takes approximately 2.6 seconds/image on the RTX 4050 Laptop GPU.
The table above is a repeat evaluation; the additional reserved plates provide
a fresh check. Weight and calorie accuracy remain unvalidated.
See the [latest evaluation report](docs/results/evaluation-round2-2026-11-17.md)
and [measurements](docs/results/evaluation-round2-2026-11-17.json).

```
image ─► GroundedSAM2 ─► food segments ─► encoder + kNN prototypes ─► dish label
             │                  │                                         │
             └── plate box ─────┴──────────► weight estimator ◄───────────┘
                                                    │ grams
                                                    ▼
                                             calorie lookup ─► kcal / protein / carbs / fat
```

| Stage | File | Status |
|---|---|---|
| 1. Segmentation (GroundingDINO boxes → SAM2 masks) | `thali/segmentation.py` | Separate localization prompts, box NMS and duplicate-mask filtering |
| 2. Matching (DINOv2 embeddings → kNN over prototypes) | `thali/matching.py` | Pretrained encoder; 3,809 reference crops, 41 dishes, nine-neighbour voting |
| 2b. Colour/texture-aware ViT | `thali/ct_vit.py` | Architecture implemented; not trained or used for the reported results |
| 3. Weight estimation | `thali/estimation.py` | **Placeholder**: area × depth × density, plate used as scale. Replace with the learned network |
| 4. Calorie lookup | `data/dish_table.csv` | **Approximate values** — verify against IFCT 2017 and the mess recipes |

The new default requires `data/prototypes_round2.npz`. The original
`config.baseline.yaml` can run without prototypes, using detector prompt labels.

## Setup (Windows and CUDA)

Keep the repository and virtual environment outside OneDrive. The measured runs
used an RTX 4050 Laptop GPU, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124,
and transformers 5.17.0. The following creates a project-local environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
$env:SAM2_BUILD_CUDA="0"
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

`sam2` installs from GitHub (needs `git`). If its optional CUDA extension fails to build on Windows,
that's fine — it only affects mask post-processing; set `$env:SAM2_BUILD_CUDA=0` before installing to skip it.
First run downloads model weights (~1 GB) from Hugging Face.

## Rebuild prototypes and run

Model caches, datasets, reference crops, and generated prototype archives are
excluded from Git. A fresh clone must build `data/prototypes_round2.npz` before
using the default configuration. Obtain the WED dataset separately and place it
under `data/datasets/WED/`, with `train/`, `test/`, `index_map.json`, and
`all_food_data.json`. See `thali/thali_data.py` for its expected folder layout.

Build the measured reference bank using training images only, excluding every
view of the additional reserved evaluation plates:

```powershell
python make_crops_from_masks.py --wed data/datasets/WED --split train --out data/ds_crops_round2 --per-class 100 --diverse --exclude-plates docs/results/round2-fresh-plates.json
python build_prototypes.py --src data/ds_crops_round2 --out data/prototypes_round2.npz
python run_pipeline.py --image path/to/thali.jpg
```

Use a fresh crop output folder if changing the sampling/exclusion settings.
The builder validates the crop manifest and saves the source plate IDs beside
the prototype archive. The default labels match WED names; the small nutrition
table does not cover every WED dish, so some nutrition fields remain unknown.

For your own labelled images, this manual workflow is also available. It builds
a custom reference bank and does not reproduce the reported dataset scores:

```powershell
# 1. Put a few thali photos in data/samples/ and run the pipeline
python run_pipeline.py --image data/samples --config config.baseline.yaml --save-crops

# 2. Sort outputs/crops/*.png into data/prototypes/<dish>/ (folder names = dish names in dish_table.csv)
python build_prototypes.py --src data/prototypes --out data/prototypes_custom.npz

# 3. Copy config.yaml to a custom config and set classifier.prototypes to
#    data/prototypes_custom.npz, then run using that config
python run_pipeline.py --image data/samples --config config.custom.yaml

# Check the colour/texture ViT and its training memory on your GPU
python check_ct_vit.py --pretrained --batch 16
```

Outputs per image in `outputs/`: `<name>_result.png` (masks + labels + grams + kcal) and `<name>_result.json`.

## Reproduce evaluation and run tests

To compare with the previous configuration, first regenerate its reference bank
in a separate folder (25 sequential training crops per class):

```powershell
python make_crops_from_masks.py --wed data/datasets/WED --split train --out data/ds_crops --per-class 25
python build_prototypes.py --src data/ds_crops --config config.baseline.yaml --out data/prototypes.npz

# Previously reported 36-plate subset of the WED test directory
python evaluate_pipeline.py --partition test --configs config.round1.yaml config.yaml --out outputs/current_comparison

# Additional reserved 36 plates, excluded from both prototype banks
python evaluate_pipeline.py --partition test --split train --plates docs/results/round2-fresh-plates.json --configs config.round1.yaml config.yaml --out outputs/fresh_comparison

python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

Evaluation saves summaries, predictions, masks, annotated images, split manifests,
and prototype hashes. Source manifests are required for reserved-plate evaluation;
any prototype/evaluation plate overlap is rejected. Tune only on development
plates. `tune_recognition.py` accepts a complete development cache generated with
`evaluate_pipeline.py --cache-features`, and writes `config.round2.yaml` without
changing the default configuration automatically.

Configuration snapshots are retained for reproducibility:

| Configuration | Purpose |
|---|---|
| `config.baseline.yaml` | Original dish-name prompt and detector thresholds |
| `config.recall.yaml` | Rejected generic-prompt/plate-containment experiment |
| `config.multiprompt.yaml`, `config.balanced.yaml` | Development threshold experiments |
| `config.precise.yaml`, `config.round1.yaml` | Previous five-neighbour default |
| `config.round2.yaml`, `config.yaml` | Selected diverse-prototype, nine-neighbour configuration |

## Historical first results (baseline, 26 Oct 2026)

This section records the original experiment and its diagnosis. Its proposed
fixes precede the measured changes described above; its settings are not the
current defaults.

We ran the full pipeline once on 12 sample thali photos from Wikimedia Commons, using the default settings.
The goal was to check that every stage connects end to end, not to measure accuracy.

**Setup for this run:** no dish prototypes yet, so dish names come straight from the detector's text prompt;
weights come from the simple placeholder formula (area × depth × density).

### Summary

✅ **The pipeline works end to end.** Image in, masks + dish labels + grams + calories out.
❌ **It misses most dishes.** Only **0–4 dishes found per thali**, while most plates have 6–10.
❌ **Many labels are wrong.** Noodles were called "rice", watermelon "rasam sweet", a water pot "sambar".

| Image | Dishes on plate | Found | What it said |
|---|---|---|---|
| thali_02 (steel thali) | 7 | **0** | nothing detected |
| thali_03 (steel tray) | 6 | 3 | rice ✓, papad → "rotiam" ✗, curd → "curry sabzi" ✗ |
| thali_05 (banana leaf) | 15+ | 2 | water pot → "sambar" ✗, pulao → "rice" ~ |
| thali_09 (compartment plate) | 8 | 4 | noodles → "rice" ✗, watermelon → "rasam sweet" ✗, salad ✓ |

<p>
  <img src="docs/results/thali_03.jpg" width="48%" alt="thali_03 result">
  <img src="docs/results/thali_05.jpg" width="48%" alt="thali_05 result">
</p>
<img src="docs/results/thali_09.jpg" width="30%" alt="thali_09 result">

*Yellow boxes = detected dishes with estimated grams and kcal. White box = detected plate.*

### Why is it missing dishes?

The first step, **GroundingDINO**, finds objects by matching image regions to the words in a text prompt.
We gave it a list of dish names (`roti . rice . dal . curry . sabzi ...`). To find the cause, we re-ran it
on two images with the confidence cut-off lowered to 0.10 to see everything it considers:

| Prompt given to GroundingDINO | thali_02: boxes with confidence ≥ 0.30 | thali_09 |
|---|---|---|
| Dish names (current) | **0** (highest score only 0.26) | 4 |
| `food .` | **8** | 4 |
| `bowl . food .` | **10** | 4 |

The plate itself was found with high confidence (0.79), so the plate was not the problem.

**1. The detector doesn't know Indian dish names.**
GroundingDINO learned from mostly Western image datasets. Words like *dal*, *sabzi* or *sambar* were rarely
in its training data, so it can't confidently link them to a picture. It does *see* the dishes (it proposed
27 candidate boxes on thali_02), but it isn't sure which word fits, so every score stays low.

**2. Its confidence is split across all 12 words.**
Because it can't pick one name, it spreads its confidence over many, which shows up in the labels it
produced: `"roti dal curry sab rasam papad sweet"`. That's also where broken labels like `"rotiam"` and `"##am"`
come from: they are word pieces glued together.

**3. The 0.30 confidence cut-off removes the rest.**
With scores stuck around 0.20–0.26, nothing passes the `box_threshold: 0.30` filter on thali_02.

**4. The model is the smallest version.** We use `grounding-dino-tiny` to fit a 6 GB laptop GPU.
Larger versions detect more reliably.

**In short:** we were asking the detector to both *find* the dishes and *name* them. It's decent at the
first and poor at the second, especially for Indian food. In the project design, naming is the job of the
**Matching stage** (encoder + kNN prototypes), not the detector.

### Why are the weights not meaningful yet?

They come from a placeholder formula (dish area × typical depth × density), not a trained model. Real
weight estimation needs the weighed-portion dataset that's still being collected.

### Alternatives and fixes

| Option | What it means | Expected effect | Effort |
|---|---|---|---|
| **1. Generic prompt** (recommended first) | Ask the detector only for `food . bowl of food .`; let kNN name the dish | Many more dishes found, no broken labels | Very low (config change) |
| **2. Lower the cut-off** | `box_threshold` 0.30 → ~0.25 | More dishes found, but some false boxes | Very low |
| **3. Keep only boxes inside the plate** | Ignore detections outside the plate area | Removes water pots, glasses, side plates | Low |
| **4. Build kNN prototypes** | Label a few cropped examples per dish | Correct dish names, including dishes not in the prompt | Medium (labelling) |
| **5. Bigger detector** | `grounding-dino-base` instead of tiny | Better recall; slower, more GPU memory | Low (may need Colab) |
| **6. Skip the detector: SAM2 "segment everything"** | SAM2 splits the whole plate into regions; kNN keeps the food ones | Finds almost every dish; more false regions to filter | Medium |
| **7. Fine-tune a detector on our own data** | Train on labelled mess thali photos (e.g. YOLO-seg or GroundingDINO fine-tune) | Best accuracy long term | High (needs dataset) |

**Plan:** try options 1–3 first (quick config changes), then 4 once a few crops are labelled.
Option 7 becomes possible once the dataset is ready.

Sample images: [thali_03](https://commons.wikimedia.org/wiki/File:Aloo_Palak,_Baigan,_Raita_%26_Chapatti_(5105346232).jpg),
[thali_05](https://commons.wikimedia.org/wiki/File:Chitpavan_Brahmin_Thali.jpg),
[thali_09](https://commons.wikimedia.org/wiki/File:Full_Meal_(Thali).jpg) from Wikimedia Commons; see each
page for author and licence. Result images are annotated derivatives.

## Tuning

### Recall experiment (17 November 2026)

`config.recall.yaml` is an experimental alternative to the original configuration.
It uses generic food prompts, a 0.25 box threshold, and requires at least 80% of
each candidate box to lie inside the detected plate. When no plate is detected,
the containment filter is skipped. It requires dish prototypes because generic
detector labels cannot identify individual dishes. This first revision was
rejected: development recall fell from 13.8% to 5.1%. It is retained for
reproducing that experiment; the current default uses separate prompts instead.

Build prototypes using training data only, then compare both configurations on
the same held-out images:

```powershell
python make_crops_from_masks.py --wed data/datasets/WED --split train --out data/ds_crops --per-class 25
python build_prototypes.py --src data/ds_crops --config config.baseline.yaml --out data/prototypes.npz
python run_pipeline.py --image data/eval_images --config config.baseline.yaml --out outputs/baseline
python run_pipeline.py --image data/eval_images --config config.recall.yaml --out outputs/recall
```

Populate `data/eval_images` with held-out photos first. Report precision and recall
with the same ground-truth matching rule for both runs; detection counts alone
are not evidence of improved accuracy. Tune on validation plates and reserve test
plates for the final comparison.

The training loop now includes the final partial accumulation group and the last
small batch, with a scheduler step count that includes these updates. Existing
checkpoints are unchanged; this correction applies to future training runs.

All settings are in `config.yaml`: separate GroundingDINO localization prompts, detection
thresholds, the real plate diameter (measure it — it sets the pixel→cm scale), and the kNN `k` /
`min_similarity`.

## Remaining training work

1. Train `ColourTextureViT` on labelled crops (classification + embedding loss); wrap it with the
   `FeatureEncoder` interface (list of PIL crops → normalised embeddings).
2. Train a weight network with the `GeometricWeightEstimator.__call__` signature
   `(image, segment, label, plate_box) -> grams`, using the weighed-portion labels.
3. Evaluate: mask IoU (segmentation), top-1 accuracy (dish), MAE in grams and kcal (weight / calories).
