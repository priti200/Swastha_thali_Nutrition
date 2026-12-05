# Thali Dish, Weight & Nutrition Estimation Pipeline

## Latest measured results (28 November 2026)

The default keeps the GroundedSAM2/DINOv2 pipeline and replaces nine-neighbour
voting with a trained linear head over the same **3,809 diverse WED training
embeddings from 183 plates**. On the same **36-plate WED test subset (407 dishes)**
used in earlier reports:

| Metric | DINOv2/kNN | DINOv2 + linear head |
|---|---:|---:|
| Precision | 66.0% | **69.4%** |
| Recall | 78.4% | **82.3%** |
| F1 | 71.7% | **75.3%** |
| Correctly named and segmented dishes | 319 | **335** |
| Localization recall | 88.0% | 88.0% |

The head added 16 correctly named and segmented dishes; localization was
unchanged. On the 12 development plates, F1 improved from **74.3% to 78.4%**.
The 36-plate result reuses an already reported test subset, so it is a repeat
comparison, not a fresh independent holdout. Weight and calorie accuracy remain
unvalidated. See the [linear-head evaluation](docs/results/evaluation-linear-2026-11-28.md)
and [round-two report](docs/results/evaluation-round2-2026-11-17.md).

```
image ─► GroundedSAM2 ─► food segments ─► DINOv2 + linear head ─► dish label
             │                  │                                         │
             └── plate box ─────┴──────────► weight estimator ◄───────────┘
                                                    │ grams
                                                    ▼
                                             calorie lookup ─► kcal / protein / carbs / fat
```

| Stage | File | Status |
|---|---|---|
| 1. Segmentation (GroundingDINO boxes → SAM2 masks) | `thali/segmentation.py` | Separate localization prompts, box NMS and duplicate-mask filtering |
| 2. Matching (DINOv2 embeddings → linear classifier) | `thali/matching.py` | Pretrained encoder; trained linear head over 3,809 WED crops, 41 dishes |
| 2b. Colour/texture-aware ViT | `thali/ct_vit.py`, `thali/ct_recognition.py` | Training, checkpoint inference and pipeline integration available via `config.ct_vit.yaml`; the DINOv2 results above do not measure this model |
| 3. Weight estimation | `thali/estimation.py` | **Placeholder**: area × depth × density, plate used as scale. Replace with the learned network |
| 4. Calories and macros | `thali/nutrition.py`, `data/dish_table.csv` | All 41 labels covered by explicitly labeled reference/category estimates; measured weights and recipe tables supported |

The default uses the tracked `data/recognition_head_round2.npz` and does not need
the prototype archive at inference time. Rebuild prototypes to retrain the head
or compare with the retained kNN configuration. The original `config.baseline.yaml`
can run without prototypes, using detector prompt labels.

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
the prototype archive. All 41 WED labels have labeled nutrition references;
many are category approximations rather than dish-specific recipes. Unrecognized
dishes retain unknown nutrition values.

## Train and run colour/texture recognition

The colour/texture model uses 15 channels: RGB (3), circular HSV features (4),
and absolute Gabor responses (8). It trains the ViT backbone, classification head,
and normalised embedding projection jointly using cross-entropy and supervised
contrastive loss. Two flipped views per crop provide contrastive positives;
preprocessing preserves RGB in [0, 1] until the model computes HSV and texture.

Use the documented `data/ds_crops_round2` crops and their `manifest.json`:

```powershell
python train_ct_vit.py --epochs 20 --batch 8 --out checkpoints/ct_vit
python run_pipeline.py --image data/samples --config config.ct_vit.yaml --out outputs/ct_vit
```

Training uses ImageNet-pretrained ViT-Small by default (downloaded if necessary).
`--batch` counts original crops; the training forward pass contains twice as many
augmented views. Reduce it if GPU memory is insufficient. `--no-pretrained` is
available for offline smoke checks. Choose a new `--out` directory for another run
to avoid overwriting an existing checkpoint, then update `classifier.checkpoint`.

The trainer splits by plate ID, keeps all views together, rejects reserved
evaluation plates, and checks that validation classes occur in training.
It writes `split.json`, per-epoch `history.json`, and `best.pt`, selected by
validation crop accuracy. The checkpoint contains architecture, class labels,
weights, and training/validation provenance; inference needs no pretrained
download for this encoder. The pipeline uses the checkpoint's classification
head directly and reports `label_source: ct_vit`. It also returns trained
embeddings. DINOv2 prototype banks and linear heads cannot be reused with these
embeddings; this mode does not load either artifact.

Compare the integrated models on development plates before a frozen test run:

```powershell
python evaluate_pipeline.py --wed ../datasets/WED --partition dev --configs config.yaml config.ct_vit.yaml --out outputs/ct_comparison
```

The evaluator checks checkpoint provenance and rejects plates used for either
training or checkpoint selection. The completed 20-epoch run reached **94.51%
validation crop accuracy**. On the same 12 full development plates, it scored
**77.03% F1**, versus **78.38%** for DINOv2 plus its linear head. `config.yaml`
therefore retains the stronger baseline; use `config.ct_vit.yaml` for the trained
colour/texture model. See the [training and integration report](docs/results/evaluation-ct-vit-2026-11-30.md).

## Calories, macros and reference estimates

Both recognition configurations calculate portion calories and protein/carbs/fat:

`portion kcal = edible portion grams × kcal per 100 g / 100`

The current table covers all 41 recognition labels: **11 use food reference
estimates and 30 use broader category estimates**. These are not measurements
of the mess recipes. For example, `phulka` uses a roti reference, `leaf-dal` uses
generic dal, and `chutney` uses coconut chutney. The latter can be substantially
different from another type of chutney. `boondi` assumes plain fried boondi,
not sweet boondi. Oil, gravy, recipe and edible-portion differences matter.

Each item's JSON includes `weight_source` and `nutrition.status`,
`nutrition.reference_dish`, and `nutrition.source`. The CLI prints the selected
reference for category estimates. Image annotations prefix calories with `~`.
Unknown dishes/nutrients remain `null`; when any item is missing a nutrient,
the corresponding meal `totals` value is `null`, with `known_totals` and
`nutrition_coverage` supplied separately. Unknown calories are never counted as
zero. Empty detection results have zero totals but do not establish an empty plate.

**The default weights remain geometric estimates.** The calorie calculator is
integrated, but calorie accuracy has not been validated against weighed meals.
You can recalculate a saved result with measured edible portion weights without
rerunning the vision models:

```powershell
python calculate_calories.py --input outputs/ct_vit/thali_01_result.json --weights measured_weights.json --out outputs/ct_vit/thali_01_measured.json
```

`measured_weights.json` maps zero-based indices in the saved `items` list to
grams, for example `{"0": 150, "2": 85}`. Unspecified items keep their original
weights. Calories/macros are refreshed from `data/dish_table.csv`; use `--table`
to select another table. A measured weight does not make an approximate recipe
reference exact.

### Replace references with kitchen recipes

`build_recipe_nutrition.py` calculates a cooked dish profile by summing nutrients
from its edible ingredients, then dividing by the **final measured cooked batch
weight**. Ingredient quantities must match the state used in the ingredient
nutrition table (raw or cooked); count oil retained in the meal and exclude
discarded portions. Water gain/loss is reflected by the final cooked weight.

An illustrative recipe JSON (replace with your actual recipe) is:

```json
[
  {
    "dish": "example-rice-curd",
    "cooked_weight_g": 200,
    "ingredients": [
      {"food": "rice", "grams": 100},
      {"food": "curd", "grams": 100}
    ],
    "source": "Replace with the kitchen recipe and measured yield"
  }
]
```

```powershell
python build_recipe_nutrition.py --ingredients data/dish_table.csv --recipes recipes.json --out data/kitchen_nutrition.csv
```

The ingredient CSV uses `dish,kcal_per_100g,protein_g,carbs_g,fat_g`, plus optional
`source`, `aliases`, `status`, `depth_cm` and `density_g_cm3`. Protein, carbohydrate
and fat columns are also grams **per 100 g**. A blank nutrient means unknown.
Aliases are separated by `|`; matching ignores case, spaces, underscores and
hyphens. Output recipes use `recipe_estimate` status. Set `dish_table` in your
pipeline configuration to the output CSV, or replace matching rows in a copy of
the complete reference table to retain other dishes. Nutrition aliases do not
change the geometric weight estimator's dish priors.

Reference provenance is in each CSV row and the
[41-dish coverage audit](docs/results/nutrition-coverage-2026-11-30.json).
Existing generic values are explicitly marked as unverified legacy estimates.
New references include [SUHRI's per-100g table](https://suhri.in/nutrition/calories-in-indian-foods),
[USDA's fruit table](https://www.ars.usda.gov/ARSUserFiles/80400535/Data/SR/SR28/reports/sr28fg09.pdf),
the [GovindJee plain-boondi label](https://www.govindjee.store/products/boondi-plain),
[published chutney composition, Table 8](https://www.phytojournal.com/archives/2018/vol7issue6/PartX/7-5-74-314.pdf),
and Swastya's [rice-kheer](https://www.swastya.ai/calories/rice-kheer) and
[bisi-bele-bath](https://www.swastya.ai/calories/bisi-bele-bath) references.
These sources describe reference foods, not the photographed portions.

## Train the weight estimator

Once the WED dataset is available locally, train the learned weight estimator
with plate-disjoint train/validation splits:

```powershell
python train_weight_estimator.py --wed data/datasets/WED --epochs 20 --out checkpoints/weight_resnet18
```

The script trains a ResNet18 crop-based gram predictor using dish masks and
`all_food_data.json`. The best checkpoint, validation MAE/RMSE, and reserved
plate IDs are saved under `checkpoints/weight_resnet18/`. The pipeline continues
to use the geometric fallback until a learned checkpoint is connected.

## Train the linear recognition head

The default linear head can be retrained from the documented WED training
prototypes. The trainer checks their provenance and rejects overlap with the
reserved evaluation plates:

```powershell
python train_recognition_head.py --prototypes data/prototypes_round2.npz --exclude-plates docs/results/round2-fresh-plates.json
```

`config.round2.yaml` retains the earlier kNN setup; `config.linear.yaml` is an
explicit snapshot of the current linear-head setup. Use the held-out test
partition only for frozen comparisons, not parameter selection.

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
| `config.round2.yaml` | Diverse-prototype, nine-neighbour kNN configuration |
| `config.linear.yaml`, `config.yaml` | DINOv2 linear recognition head; `config.yaml` is the current default |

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

1. Improve colour/texture recognition on detected crops and run an RGB-only
   ablation before a final test comparison; training and integration are complete.
2. Train a weight network with the `GeometricWeightEstimator.__call__` signature
   `(image, segment, label, plate_box) -> grams`, using the weighed-portion labels.
3. Evaluate: mask IoU (segmentation), top-1 accuracy (dish), MAE in grams and kcal (weight / calories).
