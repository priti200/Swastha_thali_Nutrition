# Hybrid system, first build and comparison (23 Dec 2026)

The hybrid is a separate module, `hybrid/`. The image-only pipeline (`thali/`, `run_pipeline.py`,
`config.yaml`) is unchanged and gives the same results as before.

## What was built

| Part | File | What it does |
|---|---|---|
| Menu hint | `hybrid/decide.py` | Dishes not on the day's menu lose 2.0 from their score: less likely, still possible. Menu names are matched to model names through the nutrition table's aliases (roti = phulka, rice = steamed-rice). Menu dishes the model cannot recognise are listed. |
| One-tap check | `hybrid/decide.py`, `hybrid/pipeline.py` | Below 0.5 confidence the dish is marked "ask" with its top 3 choices. The best guess is kept, so it still counts in the plate total. `confirm()` applies the user's answers: a choice, another dish, or "not food". |
| Nutrition with fibre | `hybrid/pipeline.py` | Every item and plate total has calories, protein, carbs, fat and fibre from `nutrition_plus`. A total stays empty if any dish lacks that value. |
| Runner | `hybrid/run.py` | `python -m hybrid.run --image photo.jpg --menu "roti, dal, rice" [--answers '{"3": "sambar"}'] [--ask-below 0.7]` |
| Comparison | `hybrid/compare.py` | Image only vs + menu vs + tap, on the same plates and trays (plan step 4). |

The tap step assumes the user answers correctly. The comparison simulates such a user: they pick the right
dish when it is among the three choices, type it otherwise, and mark regions that are mostly not food.

## WED test plates (36 plates, true names and weighed grams)

The menu is the dishes on that day's training plates. Nutrition error is the average error per plate as a % of
the average plate. As before, it uses the same table for the true and predicted values, so recipe error is not included.

| Setting | Names F1 | Asks per plate | kcal | Protein | Carbs | Fat | Fibre | Plates within 20% kcal |
|---|---|---|---|---|---|---|---|---|
| Current pipeline ("unknown" below 0.5, left out) | 77.6% | 0 | 16.4% | 18.6% | 16.1% | 20.9% | 22.6% | 69% |
| Hybrid, no menu, before taps | 75.3% | 1.8 | 12.6% | 15.4% | 13.0% | 18.2% | 20.4% | 75% |
| Hybrid, no menu, after taps | 77.5% | 1.8 | 12.4% | 14.5% | 13.2% | 15.8% | 18.7% | 78% |
| Hybrid + menu, before taps | 77.1% | 1.1 | 12.1% | 14.4% | 12.8% | 16.6% | 17.2% | 72% |
| Hybrid + menu, after taps | 77.7% | 1.1 | 12.5% | 14.3% | 13.1% | 15.1% | 16.1% | 78% |
| Hybrid + menu missing 2 dishes, after taps | 76.8% | 1.3 | 12.7% | 14.7% | 13.4% | 14.9% | 16.1% | 75% |

- The largest gain comes from keeping the best guess instead of dropping it: calorie error falls from 16.4% to 12.6%.
- On WED, taps and the menu change names little. The model already knows WED food, and most remaining errors are
  confident mistakes or badly outlined regions, which a name check cannot fix.
- The menu halves the number of questions (1.8 to 1.1 per plate) for the same accuracy.

## Amrita photos (DRAFT labels, not reviewed)

375 regions of dishes seen in more than one session, without salad. Heads are retrained with each session
held out, and menus are the session's labelled dishes padded to 12. Asks are counted per photo over every
labelled region.

| Setting | Correct before taps | Correct after taps | Asks per photo | Photos with more than 2 asks |
|---|---|---|---|---|
| Hybrid, no menu (ask below 0.5) | 60.8% | 86.1% | 1.6 | 33% |
| Hybrid + menu of 12 (ask below 0.5) | 71.5% | 81.8% | 1.0 | 11% |
| Hybrid + menu of 12, one dish missing | 68.3% | 79.7% | 1.1 | 11% |
| Hybrid, no menu, ask below 0.7 | 60.8% | 94.4% | 2.4 | 47% |
| Hybrid + menu of 12, ask below 0.7 | 70.8% | 92.7% | 2.1 | 37% |
| Hybrid + menu of 12, ask below 0.8 | 70.8% | 95.6% | 2.6 | 51% |

(The ask-threshold rows use 5 menu draws instead of 20, so they differ slightly from the 0.5 rows.)

- **The tap check is what gets Amrita names above 90%.** The right dish is among the three choices for almost
  every asked region: in the settings above, 0.2–4.5% of regions needed typing.
- **The menu makes the model more confident, so it asks less.** At the same 0.5 threshold, that leaves more
  confident mistakes (81.8% after taps vs 86.1%). With the menu, the threshold should be higher: at 0.7 it reaches
  92.7% with 2.1 asks per photo.
- **Proposal pass mark for step 5** (at least 90% after taps, at most 2 taps per tray): the closest setting is
  menu + ask below 0.7 (92.7%, 2.1 asks per photo on average). It is near the line, not clearly passing.

## Limits

- Amrita figures rest on unreviewed draft labels and simulated menus. The ask threshold was compared on the same
  data, so 0.7 is a starting point, not a tested choice. Choose it on reviewed labels and new trays.
- The simulated user is always right. Real users will sometimes tap the wrong dish or skip the question.
- A corrected name changes nutrition but not grams. The weight model does not use the dish name.
- The deployed image model knows only the 41 WED dishes. Amrita dishes such as idli are listed as
  "menu dishes the model cannot recognise yet" until a head is trained on reviewed Amrita labels.

## Reproduce

`python -m hybrid.compare` (about 3 minutes on the GPU; writes `outputs/hybrid/compare.json`).
Tests: 70 passed (8 new for the hybrid).
