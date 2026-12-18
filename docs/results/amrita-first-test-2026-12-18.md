# First test of the WED-trained models on Amrita mess photos (18 December 2026)

One reference photo from each of the 15 Amrita trays was run through the pipeline
with both trained recognisers: `config.yaml` (DINOv2 + linear head) and
`config.ct_vit.yaml` (colour/texture ViT). Segmentation is identical for both.
Outputs: `outputs/amrita_test/` (not tracked).

**There are no ground-truth labels yet.** The observations below are a visual
reading of 75 food regions estimated at 15 g or more; they are not a measured
accuracy and should be replaced by a labelled evaluation.

## Observations

- **Familiar dishes are recognised by DINOv2:** phulka (5/5 trays, confidence
  0.88-0.97), plain rice, yellow dal and the sealed curd cups were usually named
  correctly.
- **Dishes outside WED's 41 classes are always mislabelled,** because the linear head
  has no "unknown" option: tea, soup, idli, chana, sweet corn, pineapple, semiya
  and paneer were given labels such as curd, kofta-curry, phulka, boondi or
  muskmelon. A biscuit packet was labelled phulka.
- **DINOv2 signals its uncertainty; CT-ViT does not.** DINOv2 median confidence
  was 0.40 (31% of regions >= 0.5). CT-ViT median confidence was 0.94 (56% >= 0.9),
  including confident errors (curd cups as salad 0.54-0.66, a curry as Muskmelon
  0.99). On these photos CT-ViT made more errors than DINOv2 on dishes both should
  know, e.g. curd cups and phulka-adjacent regions; it appears less robust to the
  new lighting, crockery and camera.
- **Fruit and salad bowls are over-segmented** into 5-10 fragments.
- **Calories are not meaningful yet:** plate totals ranged from 215 to 1,485 kcal,
  combining wrong labels with uncalibrated geometric weights (e.g. a tea cup
  labelled rajma at 327 g).

## Implications

1. Add a rejection threshold for the linear head (report "unknown" below about
   0.4-0.5 confidence) so unknown dishes do not receive invented calories.
2. Labelled Amrita data is required to add the mess dishes; see
   `prepare_amrita.py` / `train_amrita_head.py`.
3. DINOv2 + linear head is the better starting point for Amrita fine-tuning.
   CT-ViT needs calibration (e.g. temperature scaling) and Amrita data before
   its confidence can be used.
