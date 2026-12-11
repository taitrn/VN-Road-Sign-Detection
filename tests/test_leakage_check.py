import pytest

pytest.importorskip("numpy")
from tools.leakage_check import neighbours, same_sign


def test_neighbours_counts_other_splits_only():
    split_of = {1: "train", 2: "test", 3: "test", 4: "test", 9: "val"}
    assert neighbours(split_of, "test", {"train"}, 1) == {2}
    assert neighbours(split_of, "test", {"train"}, 2) == {2, 3}
    assert neighbours(split_of, "test", {"train", "val"}, 5) == {2, 3, 4}


def test_a_confirmed_pair_needs_the_same_class_nearby():
    box = lambda c, x: dict(category_id=c, bbox=[x, 100, 20, 20])
    assert same_sign([box(1, 100)], [box(1, 170)])
    assert not same_sign([box(1, 100)], [box(2, 100)])
    assert not same_sign([box(1, 100)], [box(1, 300)])
    assert not same_sign([], [box(1, 300)])
