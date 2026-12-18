import numpy as np

from propagate_amrita_labels import normalise, propagate


def row(image, region, label="", tray="T00"):
    return {"image": image, "tray_id": tray, "region": str(region), "label": label}


def test_normalise_matches_wed_style_names():
    assert normalise("  Coconut Chutney ") == "coconut-chutney"


def test_reference_labels_propagate_to_similar_regions_only():
    embeddings = {
        "ref": np.array([[1.0, 0.0], [0.0, 1.0]]),
        "other": np.array([[0.9, 0.1], [-1.0, 0.0]]),
    }
    rows = [row("ref", 0, "Idli"), row("ref", 1, "sambar"), row("other", 0), row("other", 1)]
    out = {(r["image"], r["region"]): r for r in propagate(rows, embeddings, 0.75)}
    assert out[("ref", "0")]["label_source"] == "manual"
    assert out[("other", "0")]["label"] == "idli"
    assert out[("other", "0")]["label_source"] == "propagated"
    assert out[("other", "1")]["label"] == ""
    assert out[("other", "1")]["label_source"] == "needs review"


def test_labels_never_cross_trays():
    embeddings = {"a": np.array([[1.0, 0.0]]), "b": np.array([[1.0, 0.0]])}
    rows = [row("a", 0, "idli", tray="T00"), row("b", 0, tray="T01")]
    out = {r["image"]: r for r in propagate(rows, embeddings, 0.5)}
    assert out["b"]["label"] == ""
    assert out["b"]["label_source"] == "unlabelled tray"
