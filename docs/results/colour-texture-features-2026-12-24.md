# Colour and texture features for the gravies (24 December 2026)

**Result: no real gain.** Adding hand-made colour and texture measurements to the DINOv2
features fixed curd but made the gravies worse. Overall, names improved by about one
point on Amrita and not at all on WED. The reason is that the same gravy looks very
different at different meals, and some draft labels for the gravies may be wrong.

## What was tried

New separate module `colour_texture/` (the existing pipeline is unchanged).
For each food region, 81 numbers are measured inside its mask:

- **Colour:** CIELAB lightness, redness (a*) and yellowness (b*): mean, spread and
  percentiles; a coarse redness/yellowness histogram; a hue histogram; share of vivid
  and near-white pixels.
- **Texture:** local binary patterns at two scales (fine and coarse grain), edge strength,
  local contrast, Laplacian energy and share of shiny highlight pixels.

These were added to the 384 DINOv2 numbers and the same linear head was retrained, with
the same settings as `train_amrita_head.py`. The colour/texture block is standardised on
the training rows only. Its weight (a = 1) was fixed before the test; 0.5 and 2 are shown
only to check sensitivity.

## Results

Amrita: leave one meal session out, DRAFT labels, the 9 dishes seen at two or more meals.
WED: trained on WED training crops, scored on the 36 test plates (best guess for every
region; right name and IoU >= 0.5).

| Features | Amrita, 9 dishes | Amrita, without salad | WED F1 |
|---|---:|---:|---:|
| DINOv2 (current) | 77.4% | 60.8% | 75.3 |
| DINOv2 + colour/texture, a = 1 | 78.2% | 62.1% | 75.3 |
| a = 0.5 | 77.6% | 61.1% | 75.7 |
| a = 2 | 77.0% | 60.5% | 76.0 |
| Colour/texture only | 69.3% | 55.2% | 58.4 |

The DINOv2 rows reproduce the earlier results exactly (77.4 / 60.8 and F1 75.3).
The differences between rows are 1-5 regions out of 375 on Amrita, and under one point
on WED; they are within noise.

Per dish on Amrita (DINOv2, then DINOv2 + colour/texture):

| Dish | DINOv2 | + colour/texture |
|---|---:|---:|
| curd | 79% | **98%** |
| kofta-curry | 21% | 10% |
| rajma | 31% | 24% |
| sambar | 47% | 36% |
| tomato-soup | 13% | 19% |
| non-spicy-dal, phulka, porridge, salad | unchanged | unchanged |

Colour separates white curd cups from yellow dal well. It does not separate the
red-brown gravies.

## Why the gravies did not improve

Average colour of each gravy, per meal and tray (lightness L, redness a*, yellowness b*):

| Dish | Meal / tray | L | a* | b* |
|---|---|---:|---:|---:|
| kofta-curry | S02 / T03, T04 | 52-55 | 11-12 | 36-38 |
| kofta-curry | S07 / T13, T14 | 49-51 | 22-23 | 52-54 |
| rajma | S02 / T03, T04 | 49-50 | 8-10 | 25-29 |
| sambar | S02, S07 | 50-51 | 7-9 | 44-51 |
| sambar | S05 / T10 | 36.5 | 12 | 34 |
| tomato-soup | S00, S01 | 42-46 | 20-24 | 26-36 |
| tomato-soup | S02 / T04 | 62 | 15 | 53 |

1. **The same dish changes between meals** (recipe, amount of oil, lighting) by more than
   two different dishes differ. Kofta curry at S07 is much redder and yellower than at
   S02; sambar at S05 is much darker. With only 2-3 meals per gravy, the model cannot
   learn what stays the same.
2. **Some draft labels may be wrong.** Rajma and kofta curry at S02 have almost the same
   colour and sit on the same trays, so the two bowls may be swapped. The tomato soup on
   T04 looks like dal, unlike every other tomato soup. These need the label review.

## Conclusion

- Not used in the hybrid: the gain is within noise.
- The colour/texture code is kept so it can be re-tested once the labels are reviewed
  and more meals are photographed. It is cheap (about 12 ms per region).
- For the gravies, the menu hint and the one-tap check remain the practical answer until
  there are photos from more meals.

```powershell
python -m colour_texture.experiment     # about 3 minutes; outputs/colour_texture/results.json
python -m pytest tests/test_colour_texture.py
```
