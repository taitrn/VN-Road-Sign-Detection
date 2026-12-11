import pytest

pytest.importorskip("numpy")
from tools.leakage_check import neighbours


def test_neighbours_counts_other_splits_only():
    split_of = {1: "train", 2: "test", 3: "test", 4: "test", 9: "val"}
    assert neighbours(split_of, "test", {"train"}, 1) == {2}
    assert neighbours(split_of, "test", {"train"}, 2) == {2, 3}
    assert neighbours(split_of, "test", {"train", "val"}, 5) == {2, 3, 4}
