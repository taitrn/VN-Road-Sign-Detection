import pytest

pytest.importorskip("numpy")
pytest.importorskip("PIL")
from tools.error_analysis import analyse, iou


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert iou([0, 0, 10, 10], [5, 0, 10, 10]) == pytest.approx(1 / 3)
    assert iou([0, 0, 1, 1], [5, 5, 1, 1]) == 0


def test_every_box_gets_exactly_one_outcome():
    box = lambda x, c: dict(image_id=1, category_id=c, bbox=[x, 0, 10, 10], area=100)
    truth = dict(images=[dict(id=1)], annotations=[box(0, 1), box(50, 1), box(100, 2)])
    found = [dict(image_id=1, category_id=c, bbox=[x, 0, 10, 10], score=s)
             for x, c, s in ((0, 1, 0.9), (50, 2, 0.8), (200, 1, 0.7), (100, 2, 0.1))]
    result = analyse(truth, found, {1: "A", 2: "B"})
    assert result["by_size"]["<16^2"] == dict(correct=1, wrong_class=1, missed=1)
    assert result["false_positives"] == 1 and result["images_without_error"] == 0
    assert result["confusions"] == [dict(true="A", predicted="B", count=1)]
