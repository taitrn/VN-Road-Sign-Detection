import csv

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
pytest.importorskip("yaml")
from pathlib import Path

from tools.scene_split import assign, build, components, read_split, source_of

MANIFEST = Path(__file__).resolve().parents[1] / "configs/splits/scene_split.csv"


def test_components_are_transitive_and_ordered_by_size():
    assert components(5, [(3, 4), (2, 3)]).tolist() == [1, 2, 0, 0, 0]


def test_a_class_seen_in_one_scene_stays_in_train():
    images = np.full(12, 10)
    boxes = np.zeros((12, 3), int)
    boxes[:, 0] = 20
    boxes[4, 1] = 5
    result = assign(images, boxes, starts=2, steps=400)
    assert result[4] == 0 and set(result) == {0, 1, 2}


def test_committed_split_keeps_every_scene_in_one_split():
    plan = read_split(MANIFEST)
    assert len(plan) == 3216
    scenes = {}
    for scene, split in plan.values():
        scenes.setdefault(scene, set()).add(split)
    assert all(len(s) == 1 for s in scenes.values())
    # The portrait clip that the old split spread over all three sets.
    assert len({plan[f"{k:04d}"][1] for k in range(1319, 1358)}) == 1


def test_build_drops_crops_whose_source_left_train(tmp_path):
    cache = tmp_path / "old"
    for split, stems in {"train": ["0001", "0002", "0001_aug_3_1", "0002_aug_4_1"], "val": ["0003"], "test": ["0004"]}.items():
        (cache / "images" / split).mkdir(parents=True)
        (cache / "labels" / split).mkdir(parents=True)
        for stem in stems:
            (cache / "images" / split / f"{stem}.jpg").write_bytes(stem.encode())
            (cache / "labels" / split / f"{stem}.txt").write_bytes(b"1 0.5 0.5 0.1 0.1\r\n")
    (cache / "data.yaml").write_text("path: X\ntrain: images/train\n", encoding="utf-8")
    table = tmp_path / "split.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([["stem", "scene", "split"], ["0001", 0, "train"], ["0002", 1, "test"], ["0003", 2, "val"], ["0004", 3, "train"]])
    out = tmp_path / "new"
    build(cache, table, out)
    assert sorted(p.name for p in (out / "images/train").iterdir()) == ["0001.jpg", "0001_aug_3_1.jpg", "0004.jpg"]
    assert [p.name for p in (out / "images/test").iterdir()] == ["0002.jpg"]
    assert (out / "labels/test/0002.txt").read_bytes() == b"1 0.5 0.5 0.1 0.1\n"
    assert source_of("0365_aug_42_2") == "0365"
