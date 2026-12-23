"""Hybrid pipeline: the existing image pipeline plus a menu hint, one-tap checks and fibre.

Reuses thali.pipeline.ThaliPipeline for finding food, embeddings and grams, and changes only
how names are chosen and how nutrition is added up. The original pipeline is not modified.

    hp = HybridPipeline.from_config("config.yaml")
    result = hp.run(image, menu=["phulka", "dal", "rice", "curd"])
    result["to_ask"]                     # indices of dishes to confirm, each with 3 choices
    result = confirm(result, {2: "sambar", 4: NOT_FOOD}, hp.table)
"""
from copy import deepcopy

import numpy as np

from nutrition_plus import NutritionTable
from thali.pipeline import ThaliPipeline, load_config
from thali.postprocessing import fragment_groups
from thali.segmentation import Segment

from .decide import ASK_BELOW, CHOICES, MENU_PENALTY, decide, match_menu, probabilities, same_dish

NOT_FOOD = "not-food"


def weigh(base, image, segments, labels, plate_box):
    """Grams per region, weighing touching same-name pieces together (as the base pipeline does)."""
    grams = {}
    for group in fragment_groups([s.mask for s in segments], labels):
        if len(group) == 1:
            grams[group[0]] = base.weigher(image, segments[group[0]], labels[group[0]], plate_box)
            continue
        mask = np.logical_or.reduce([segments[i].mask for i in group])
        box = np.array([min(segments[i].box[0] for i in group), min(segments[i].box[1] for i in group),
                        max(segments[i].box[2] for i in group), max(segments[i].box[3] for i in group)])
        total = base.weigher(image, Segment(box, mask, 1.0, ""), labels[group[0]], plate_box)
        area = sum(segments[i].area for i in group)
        for i in group:
            grams[i] = round(total * segments[i].area / max(area, 1), 1)
    return [grams[i] for i in range(len(segments))]


def totals(items, table):
    """Plate totals over every item still counted (not removed as 'not food')."""
    counted = [item for item in items if item["status"] != "removed"]
    plate = table.plate([(item["dish"], item["grams"]) for item in counted])
    unconfirmed = [i for i, item in enumerate(items) if item["status"] == "ask"]
    return {"totals": plate["totals"], "known_totals": plate["known_totals"],
            "missing": plate["missing"], "unconfirmed_items": unconfirmed}


class HybridPipeline:
    def __init__(self, base, table, menu_penalty=MENU_PENALTY, ask_below=ASK_BELOW, choices=CHOICES):
        if base.linear_classifier is None:
            raise ValueError("The hybrid pipeline needs classifier.mode: linear")
        self.base, self.table = base, table
        self.menu_penalty, self.ask_below, self.choices = menu_penalty, ask_below, choices
        self.head = base.linear_classifier
        self.key = same_dish(table)

    @classmethod
    def from_config(cls, path, table_path=None, **options):
        cfg, root = load_config(path)
        table = NutritionTable(table_path) if table_path else NutritionTable()
        return cls(ThaliPipeline(cfg, root), table, **options)

    def logits(self, embeddings):
        return embeddings @ self.head.weights.T + self.head.bias

    def run(self, image, menu=None):
        image = image.convert("RGB")
        segments, plate_box = self.base.segmenter(image)
        menu_labels, not_in_model = match_menu(menu or [], self.head.labels, self.key)
        decisions = []
        if segments:
            embeddings = self.base.encoder([s.crop(image) for s in segments])
            probs = probabilities(self.logits(embeddings), self.head.labels, menu_labels, self.menu_penalty)
            decisions = decide(probs, self.head.labels, self.ask_below, self.choices)
        grams = weigh(self.base, image, segments, [d["dish"] for d in decisions], plate_box)
        items = []
        for seg, d, g in zip(segments, decisions, grams):
            items.append({**d, "box": [round(float(v), 1) for v in seg.box], "grams": g,
                          "weight_source": getattr(self.base.weigher, "name", "unspecified"),
                          "nutrition": self.table.portion(d["dish"], g)})
        return {"items": items, **totals(items, self.table),
                "to_ask": [i for i, item in enumerate(items) if item["status"] == "ask"],
                "menu": list(menu or []), "menu_not_in_model": not_in_model,
                "plate_box": None if plate_box is None else [round(float(v), 1) for v in plate_box],
                "segments": segments}


def confirm(result, answers, table):
    """Apply the user's answers {item index: dish name or NOT_FOOD}; grams are kept as estimated.

    The weight model does not use the dish name, so a corrected name changes nutrition but not grams.
    """
    result = deepcopy({k: v for k, v in result.items() if k != "segments"})
    for index, answer in answers.items():
        index = int(index)
        if not 0 <= index < len(result["items"]):
            raise ValueError(f"No item {index}")
        item = result["items"][index]
        if answer == NOT_FOOD:
            item.update(status="removed", nutrition={k: None for k in item["nutrition"]})
            continue
        item.update(dish=answer, status="confirmed",
                    picked_from_choices=answer in [c["dish"] for c in item["choices"]],
                    nutrition=table.portion(answer, item["grams"]))
    result.update(totals(result["items"], table))
    result["to_ask"] = [i for i, item in enumerate(result["items"]) if item["status"] == "ask"]
    return result
