import pytest

from label_review.apply_review import apply


def labels():
    return [{"tray_id": "T00", "image": "IMG_1", "region": "0", "label": "tomato-soup", "check": "yes"},
            {"tray_id": "T00", "image": "IMG_1", "region": "1", "label": "curd", "check": ""}]


def review(region, draft, mine):
    return {"tray_id": "T00", "image": "IMG_1", "region": region, "draft_label": draft,
            "your_label": mine, "notes": ""}


def test_reviewed_names_are_saved_and_blank_rows_left_alone():
    rows, changes, new = apply(labels(), [review("0", "tomato-soup", "rasam"), review("1", "curd", "")],
                               {"rasam", "curd", "tomato-soup"})
    assert rows[0]["label"] == "rasam" and rows[0]["check"] == "reviewed"
    assert rows[1] == labels()[1]
    assert changes == [(("T00", "IMG_1", "0"), "tomato-soup", "rasam")] and new == []


def test_confirming_the_draft_marks_it_reviewed_without_a_change():
    rows, changes, _ = apply(labels(), [review("0", "tomato-soup", "tomato-soup")], {"tomato-soup"})
    assert rows[0]["check"] == "reviewed" and changes == []


def test_new_names_are_listed():
    _, _, new = apply(labels(), [review("0", "tomato-soup", "rava-kesari")], {"tomato-soup"})
    assert new == ["rava-kesari"]


@pytest.mark.parametrize("item,message", [
    (review("0", "kofta-curry", "rasam"), "make a new page"),
    (review("9", "tomato-soup", "rasam"), "No such region"),
    (review("0", "tomato-soup", "Tomato Soup"), "lower case"),
])
def test_stale_unknown_or_badly_written_rows_are_refused(item, message):
    with pytest.raises(ValueError, match=message):
        apply(labels(), [item], {"rasam"})
